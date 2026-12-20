// SPDX-License-Identifier: MIT
//
// Smithay's renderer traits, over the Vulkan pieces in the rest of this crate.
//
// This is the layer that lets `smithay::desktop::space::render_output` drive a
// Vulkan renderer without knowing it is one.
//
// One shape difference is worth explaining. Smithay's `Frame` hands textures
// to the renderer *during* the frame, but Vulkan forbids layout transitions
// and queue ownership transfers inside a render pass — so a texture first seen
// mid-frame could not legally be acquired. The resolution is to acquire at
// import time instead: `import_dmabuf` submits the barrier that takes the
// image from the foreign queue and leaves it in SHADER_READ_ONLY_OPTIMAL, so
// by the time a frame draws with it there is nothing left to transition. That
// is also why the import cache matters for correctness of cost rather than
// just speed: without it every frame would re-import and re-submit.

use ash::vk;
use smithay::backend::allocator::dmabuf::{Dmabuf, WeakDmabuf};
use smithay::backend::allocator::{Format, Fourcc};
use smithay::backend::renderer::sync::SyncPoint;
use smithay::backend::renderer::{
    Bind, Color32F, ContextId, DebugFlags, ExportMem, Frame, FrameContext, ImportDma, ImportMem,
    Renderer, RendererSuper, Texture, TextureFilter,
};
use smithay::utils::{Buffer as BufferCoord, Physical, Rectangle, Size, Transform};

use crate::command::Commands;
use crate::image::{Image, Purpose};
use crate::pipeline::Pipelines;
use crate::{format, Device};

/// Anything that can go wrong in the renderer.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Vulkan(#[from] vk::Result),

    /// A rectangle, format or transform this renderer cannot express.
    #[error("{0}")]
    Unsupported(String),

    #[error("{0:#}")]
    Other(#[from] anyhow::Error),
}

/// A client buffer, imported and ready to sample.
///
/// Cloning is cheap and shares the underlying image: Smithay hands textures
/// around by value and expects that to be free.
#[derive(Debug, Clone)]
pub struct VulkanTexture {
    image: std::sync::Arc<Image>,
    /// The buffer's y axis runs the other way. An shm client may say so, and
    /// the flip is applied when sampling rather than by copying the rows in a
    /// different order.
    flipped: bool,
    /// Only images this renderer allocated can be uploaded into. A DMA-BUF is
    /// the client's memory and writing to it would be a data race with the
    /// client, not an optimisation.
    uploadable: bool,
    /// What the pixels in this buffer mean. Defaults to SDR sRGB, which is
    /// what a client that says nothing is assumed to have sent.
    description: crate::color::Description,
    /// How this surface's content is tone mapped when its peak luminance is
    /// above what the output can show. A window rule says; `on` is what a
    /// surface that said nothing gets, as in Hyprland.
    tonemap: crate::color::TonemapMode,
}

impl VulkanTexture {
    pub fn image(&self) -> &Image {
        &self.image
    }

    pub fn is_flipped(&self) -> bool {
        self.flipped
    }

    pub fn description(&self) -> &crate::color::Description {
        &self.description
    }

    /// Say what this buffer's pixels mean.
    ///
    /// Taken by value because a texture is a cheap handle: the caller gets a
    /// second view of the same image with a different description, which is
    /// what a client changing its image description mid-stream produces.
    pub fn with_description(mut self, description: crate::color::Description) -> Self {
        self.description = description;
        self
    }

    /// Say how this buffer's content is tone mapped. Taken by value for the
    /// same reason the description is.
    pub fn with_tonemap(mut self, tonemap: crate::color::TonemapMode) -> Self {
        self.tonemap = tonemap;
        self
    }
}

impl Texture for VulkanTexture {
    fn width(&self) -> u32 {
        self.image.width()
    }

    fn height(&self) -> u32 {
        self.image.height()
    }

    fn format(&self) -> Option<Fourcc> {
        Some(self.image.fourcc())
    }
}

/// A render target, borrowed from the `Dmabuf` it was bound from.
#[derive(Debug)]
pub struct VulkanFramebuffer<'buffer> {
    image: std::sync::Arc<Image>,
    _borrow: std::marker::PhantomData<&'buffer mut Dmabuf>,
}

impl VulkanFramebuffer<'_> {
    /// The image behind this target.
    ///
    /// Handed out because a background blur captures into a target and then
    /// samples the same image back; importing it a second time would be a
    /// second `VkImage` over the same memory, with its own layout.
    pub fn image(&self) -> &std::sync::Arc<Image> {
        &self.image
    }
}

impl Texture for VulkanFramebuffer<'_> {
    fn width(&self) -> u32 {
        self.image.width()
    }

    fn height(&self) -> u32 {
        self.image.height()
    }

    fn format(&self) -> Option<Fourcc> {
        Some(self.image.fourcc())
    }
}

/// Something that can allocate a DMA-BUF.
///
/// A trait of its own rather than Smithay's `Allocator` because that one has
/// associated types, which cannot be made into a trait object — and the point
/// here is for the renderer to hold *an* allocator without being generic over
/// which, or gaining a GBM device it does not otherwise need.
pub trait DmabufAllocator {
    fn allocate(
        &mut self,
        width: u32,
        height: u32,
        format: Fourcc,
        modifiers: &[smithay::backend::allocator::Modifier],
    ) -> anyhow::Result<Dmabuf>;
}

impl<A> DmabufAllocator for smithay::backend::allocator::gbm::GbmAllocator<A>
where
    // The same bound Smithay puts on its own Allocator impl for GbmAllocator.
    A: std::os::fd::AsFd + 'static,
{
    fn allocate(
        &mut self,
        width: u32,
        height: u32,
        format: Fourcc,
        modifiers: &[smithay::backend::allocator::Modifier],
    ) -> anyhow::Result<Dmabuf> {
        use smithay::backend::allocator::dmabuf::AsDmabuf;
        use smithay::backend::allocator::Allocator as _;

        let buffer = self
            .create_buffer(width, height, format, modifiers)
            .map_err(|e| anyhow::anyhow!("gbm allocation: {e}"))?;
        buffer
            .export()
            .map_err(|e| anyhow::anyhow!("exporting the gbm buffer: {e}"))
    }
}

/// A Vulkan renderer for Smithay.
pub struct VulkanRenderer {
    device: Device,
    commands: Commands,
    pipelines: Pipelines,
    context_id: ContextId<VulkanTexture>,
    debug_flags: DebugFlags,

    /// Imported client buffers, so a surface is not re-imported every frame.
    ///
    /// A `Vec` rather than a map because `WeakDmabuf` is compared by identity
    /// and the list is short — a compositor has as many entries here as it has
    /// mapped surfaces.
    ///
    /// The middle element is the representation the import honoured. A buffer
    /// is cached by its identity alone only among imports that agree on what
    /// its Y′CbCr code words mean: the conversion is baked into the image the
    /// way no RGB description is, so reusing an entry made under a different
    /// declaration would show one client's declared matrix to another's.
    imported: Vec<(
        WeakDmabuf,
        Option<crate::color::Representation>,
        VulkanTexture,
    )>,

    /// Render targets, keyed the same way. Binding the same output buffer each
    /// frame is the common case, and re-importing it would mean a
    /// vkCreateImage and a memory allocation per frame.
    targets: Vec<(WeakDmabuf, std::sync::Arc<Image>)>,

    /// Optional, because a renderer does not need one: buffers normally
    /// arrive from clients or from the compositor's own swapchain. It is
    /// required only for `Offscreen`, which has to create its own targets.
    allocator: Option<Box<dyn DmabufAllocator>>,

    /// Textures for shm `wl_buffer`s, so a surface that commits every frame is
    /// updated in place rather than reallocated. Keyed by object id; see
    /// `VulkanRenderer::forget_shm_buffer`.
    #[cfg(feature = "wayland")]
    pub(crate) shm: crate::wayland::ShmCache,

    /// What the output expects. Every textured draw converts into this.
    output: crate::color::Description,

    /// The output's colour transform, when it has one: the cube an ICC profile
    /// was baked into, sampled by the LUT variants of the pipelines. Absent is
    /// the ordinary path, untouched.
    color_lut: Option<crate::lut::ColorLut>,

    /// Which cube `color_lut` holds, as the compositor named it. A profile
    /// does not change between frames, and a compositor switches cubes only
    /// when the output it is drawing does — so the token is what keeps the
    /// upload to once per profile rather than once per frame per output.
    color_lut_token: Option<u64>,

    /// What a surface's buffers are assumed to contain when the client
    /// declared no image description. See [`crate::color::SdrEotf`]. Read by
    /// the `wl_buffer` imports, which live in their own module.
    pub(crate) sdr: crate::color::SdrEotf,

    /// Reusable growable staging buffer for SHM / CPU-memory uploads.
    ///
    /// Declared after `commands` so `Commands::drop` waits for all in-flight
    /// submissions before this buffer is destroyed.
    upload_staging: Option<crate::staging::Staging>,

    #[cfg(test)]
    upload_staging_allocs: usize,

    /// Reusable scissor rectangle scratch storage borrowed by [`VulkanFrame`]
    /// during recording so draw calls do not heap-allocate per draw.
    scratch_scissors: Vec<Rectangle<i32, Physical>>,
}

impl std::fmt::Debug for VulkanRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanRenderer")
            .field("device", &self.device.name())
            .field("imported", &self.imported.len())
            .finish()
    }
}

impl VulkanRenderer {
    pub fn new(device: &Device) -> Result<Self, Error> {
        Ok(Self {
            device: device.clone(),
            commands: Commands::new(device)?,
            pipelines: Pipelines::new(device)?,
            context_id: ContextId::default(),
            debug_flags: DebugFlags::empty(),
            imported: Vec::new(),
            targets: Vec::new(),
            allocator: None,
            #[cfg(feature = "wayland")]
            shm: Vec::new(),
            output: crate::color::Description::default(),
            color_lut: None,
            color_lut_token: None,
            sdr: crate::color::SdrEotf::default(),
            upload_staging: None,
            #[cfg(test)]
            upload_staging_allocs: 0,
            scratch_scissors: Vec::new(),
        })
    }

    /// Say what SDR content is assumed to contain when a client declares
    /// nothing, or declares sRGB and the compositor asked for the forced mode.
    ///
    /// Applies from the next import: the description rides on the texture, and
    /// a texture imported before this call keeps the one it was given.
    pub fn set_sdr_eotf(&mut self, eotf: crate::color::SdrEotf) {
        self.sdr = eotf;
    }

    /// Give this renderer a display colour cube, or take it away.
    ///
    /// The token names the cube: asking for the one already uploaded is free,
    /// which is what makes it safe for a compositor to state the output's cube
    /// before every frame. `data` is `size³` RGBA samples with red varying
    /// fastest; `None` goes back to the ordinary pipelines. A cube that cannot
    /// be uploaded leaves the renderer as it was, so a profile the driver
    /// refuses cannot take the screen with it.
    pub fn set_color_lut(&mut self, cube: Option<(u64, &[[f32; 4]])>) -> Result<(), Error> {
        let token = cube.map(|(token, _)| token);
        if self.color_lut_token == token {
            return Ok(());
        }
        if self.color_lut.is_some() {
            // Any in-flight frame in the ring may still be sampling the old cube.
            let _ = self.commands.wait_all(std::time::Duration::from_secs(5));
        }
        match cube {
            Some((_, data)) => {
                let side = (data.len().max(1) as f64).cbrt();
                let size = side.round() as u32;
                match crate::lut::ColorLut::upload(&self.device, size, data) {
                    Ok(lut) => self.color_lut = Some(lut),
                    Err(e) => {
                        // The previous cube may belong to another output, so it
                        // goes too: the parametric path is wrong for this panel
                        // but not wrong for every other one. The token is kept
                        // so the compositor is told once rather than per frame.
                        self.color_lut = None;
                        self.color_lut_token = token;
                        return Err(Error::Other(e));
                    }
                }
            }
            None => self.color_lut = None,
        }
        self.color_lut_token = token;
        Ok(())
    }

    /// A renderer that can also allocate its own render targets.
    ///
    /// Only needed for [`smithay::backend::renderer::Offscreen`]; everything
    /// else takes the buffers it is given.
    pub fn with_allocator(
        device: &Device,
        allocator: impl DmabufAllocator + 'static,
    ) -> Result<Self, Error> {
        let mut renderer = Self::new(device)?;
        renderer.allocator = Some(Box::new(allocator));
        Ok(renderer)
    }

    /// What the output expects; textures are converted into it.
    pub fn output_description(&self) -> &crate::color::Description {
        &self.output
    }

    /// Set what the output expects.
    ///
    /// An HDR output would be PQ with BT.2020 primaries; an ordinary one is
    /// the sRGB default. Everything drawn is converted into this, which is
    /// what lets an SDR and an HDR surface share a screen without one of them
    /// being wrong.
    pub fn set_output_description(&mut self, description: crate::color::Description) {
        self.output = description;
    }

    pub fn can_allocate(&self) -> bool {
        self.allocator.is_some()
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Whether either DMA-BUF cache holds an entry whose buffer is gone.
    fn has_dead_cache_entries(&self) -> bool {
        self.imported.iter().any(|(weak, ..)| weak.is_gone())
            || self.targets.iter().any(|(weak, _)| weak.is_gone())
    }

    /// Drop cache entries whose buffer is gone.
    fn reap(&mut self) {
        self.imported.retain(|(weak, ..)| !weak.is_gone());
        self.targets.retain(|(weak, _)| !weak.is_gone());
    }

    /// Drop every cache entry, whether or not its buffer is still alive.
    ///
    /// The strong form of [`VulkanRenderer::reap`], for when the images are
    /// wrong rather than merely unused: a device that was lost and came back,
    /// or a multi-GPU arrangement where the import was made against a device
    /// that is no longer the one drawing. Reaping cannot fix either, because
    /// the client's buffer is alive and the entry keyed by it is the stale
    /// thing.
    ///
    /// A dropped entry is not a lost surface. The next import recreates it —
    /// from the same dmabuf, or by uploading the shm pool again — so this
    /// costs the imports it discards and nothing else.
    fn purge(&mut self) -> Result<(), Error> {
        // Clearing these drops the last `Arc<Image>` for anything the
        // compositor is not itself holding, and a `VkImage` destroyed while a
        // submission still reads it is a use-after-free. `Image`'s drop has a
        // `device_wait_idle` backstop for exactly this, but it runs per image;
        // waiting once here across all ring slots is the same guarantee for one
        // fence wait, and it also retires the semaphores those submissions held.
        self.commands.wait_all(std::time::Duration::from_secs(5))?;
        self.imported.clear();
        self.targets.clear();
        self.upload_staging = None;
        // Shm textures are this renderer's own images, uploaded from the
        // client's pool. They are as stale as the imports are, and the pool
        // they came from is still mapped, so the next commit uploads it again.
        #[cfg(feature = "wayland")]
        self.shm.clear();
        Ok(())
    }

    /// Wait for a sync point, on the GPU where possible.
    ///
    /// An exportable fence becomes a semaphore the next submission waits on,
    /// so nothing blocks here. A sync point that cannot be exported — one
    /// backed by something other than a fence fd — leaves no choice but to
    /// wait on the CPU.
    fn wait_for(&mut self, sync: &SyncPoint) -> Result<(), Error> {
        if sync.is_reached() {
            return Ok(());
        }
        if let Some(fd) = sync.export() {
            return self.commands.wait_on(fd).map_err(Error::from);
        }
        sync.wait()
            .map_err(|_| Error::Unsupported("interrupted waiting for a sync point".to_owned()))
    }

    /// Take an imported image from the foreign queue, once.
    ///
    /// Submitted on its own rather than folded into a frame, because this has
    /// to happen outside any render pass.
    fn acquire_now(&mut self, image: &Image, layout: vk::ImageLayout) -> Result<(), Error> {
        let barrier = image.acquire_barrier(layout);
        let buffer = self.commands.begin()?;
        unsafe {
            self.device.handle().cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
        self.commands.submit_unsignaled()?;
        Ok(())
    }
}

impl RendererSuper for VulkanRenderer {
    type Error = Error;
    type TextureId = VulkanTexture;
    type Framebuffer<'buffer> = VulkanFramebuffer<'buffer>;
    type Frame<'frame, 'buffer>
        = VulkanFrame<'frame, 'buffer>
    where
        'buffer: 'frame,
        Self: 'frame;
}

impl Renderer for VulkanRenderer {
    fn context_id(&self) -> ContextId<Self::TextureId> {
        self.context_id.clone()
    }

    fn downscale_filter(&mut self, _filter: TextureFilter) -> Result<(), Self::Error> {
        // The sampler is created linear and is not swapped per draw. Changing
        // it would mean a second sampler and a second descriptor push; nothing
        // asks for nearest yet.
        Ok(())
    }

    fn upscale_filter(&mut self, _filter: TextureFilter) -> Result<(), Self::Error> {
        Ok(())
    }

    fn set_debug_flags(&mut self, flags: DebugFlags) {
        self.debug_flags = flags;
    }

    fn debug_flags(&self) -> DebugFlags {
        self.debug_flags
    }

    fn render<'frame, 'buffer>(
        &'frame mut self,
        framebuffer: &'frame mut Self::Framebuffer<'buffer>,
        output_size: Size<i32, Physical>,
        dst_transform: Transform,
    ) -> Result<Self::Frame<'frame, 'buffer>, Self::Error>
    where
        'buffer: 'frame,
    {
        VulkanFrame::begin(self, framebuffer, output_size, dst_transform)
    }

    fn wait(&mut self, sync: &SyncPoint) -> Result<(), Self::Error> {
        self.wait_for(sync)
    }

    fn cleanup_texture_cache(&mut self) -> Result<(), Self::Error> {
        if self.has_dead_cache_entries() {
            // Drain in-flight ring slots once before dropping dead `Arc<Image>`s.
            self.commands.wait_all(std::time::Duration::from_secs(5))?;
            self.reap();
        }
        Ok(())
    }

    fn invalidate_caches(&mut self) -> Result<(), Self::Error> {
        self.purge()
    }
}

impl ImportDma for VulkanRenderer {
    fn dmabuf_formats(&self) -> smithay::backend::allocator::format::FormatSet {
        format::importable(self.device.physical(), format::COMMON_FORMATS)
            .into_iter()
            .collect()
    }

    fn has_dmabuf_format(&self, format: Format) -> bool {
        // The same rule `importable` applies, and it has to stay the same
        // rule: a format advertised there and refused here is a client whose
        // buffer is rejected after a successful negotiation.
        let yuv = format::is_yuv(format.code);
        format::modifiers(self.device.physical(), format.code)
            .into_iter()
            .any(|s| {
                s.modifier == format.modifier
                    && if yuv {
                        s.ycbcr_sampling()
                    } else {
                        s.sampling && s.planes == 1
                    }
            })
    }

    fn import_dmabuf(
        &mut self,
        dmabuf: &Dmabuf,
        _damage: Option<&[Rectangle<i32, BufferCoord>]>,
    ) -> Result<Self::TextureId, Self::Error> {
        self.import_dmabuf_rep(dmabuf, None)
    }
}

impl VulkanRenderer {
    /// Import a client buffer, honouring what its surface declared about its
    /// Y′CbCr code words.
    ///
    /// The same buffer can be imported under two declarations — one surface
    /// saying BT.601 and another, or a later commit, saying BT.709 — and the
    /// conversion is baked into the image, so the cache key is the pair, not
    /// the buffer alone. Non-YUV buffers never carry one: for them every
    /// declaration is dropped before the lookup, which keeps a compositor
    /// whose RGB clients outnumber everything else down to one entry each.
    pub(crate) fn import_dmabuf_rep(
        &mut self,
        dmabuf: &Dmabuf,
        representation: Option<crate::color::Representation>,
    ) -> Result<VulkanTexture, Error> {
        use smithay::backend::allocator::Buffer as _;
        let representation = representation.filter(|_| crate::format::is_yuv(dmabuf.format().code));
        if let Some((_, _, texture)) = self.imported.iter().find(|(weak, rep, _)| {
            weak.upgrade().as_ref() == Some(dmabuf) && *rep == representation
        }) {
            // Already imported and already acquired. The client may have
            // painted into it since, but the image and its memory are the
            // same; re-importing would allocate a second one over the same fd.
            return Ok(texture.clone());
        }
        // Reap dead entries on cache miss so the cache stays bounded without
        // scanning or dropping images on the hot cache-hit path.
        self.reap();

        let image = Image::import_with(&self.device, dmabuf, Purpose::Sample, representation)?;
        self.acquire_now(&image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;

        let texture = VulkanTexture {
            image: std::sync::Arc::new(image),
            flipped: false,
            uploadable: false,
            description: crate::color::Description::default(),
            tonemap: crate::color::TonemapMode::default(),
        };
        self.imported
            .push((dmabuf.weak(), representation, texture.clone()));
        Ok(texture)
    }
}

impl ImportMem for VulkanRenderer {
    fn import_memory(
        &mut self,
        data: &[u8],
        format: Fourcc,
        size: Size<i32, BufferCoord>,
        flipped: bool,
    ) -> Result<Self::TextureId, Self::Error> {
        let (width, height) = (size.w.max(0) as u32, size.h.max(0) as u32);
        if width == 0 || height == 0 {
            return Err(Error::Unsupported("a zero-sized memory import".to_owned()));
        }

        let texture = self.allocate_upload_texture(width, height, format, flipped)?;
        let whole = Rectangle::from_size(size);
        self.upload(&texture, data, whole, vk::ImageLayout::UNDEFINED)?;
        Ok(texture)
    }

    fn update_memory(
        &mut self,
        texture: &Self::TextureId,
        data: &[u8],
        region: Rectangle<i32, BufferCoord>,
    ) -> Result<(), Self::Error> {
        if !texture.uploadable {
            // A DMA-BUF is the client's memory. Writing into it would be a
            // data race with the client rather than an update.
            return Err(Error::Unsupported(
                "this texture was imported from a dmabuf and cannot be uploaded into".to_owned(),
            ));
        }
        // Already in SHADER_READ_ONLY_OPTIMAL from the previous upload, and
        // its contents outside the region have to survive.
        self.upload(
            texture,
            data,
            region,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
    }

    fn mem_formats(&self) -> Box<dyn Iterator<Item = Fourcc>> {
        // The four shm formats every Wayland compositor is expected to take.
        // Argb8888 and Xrgb8888 are the two wl_shm guarantees.
        Box::new(
            [
                Fourcc::Argb8888,
                Fourcc::Xrgb8888,
                Fourcc::Abgr8888,
                Fourcc::Xbgr8888,
            ]
            .into_iter(),
        )
    }
}

/// Align `offset` up to `align` (a power of two), checking for overflow.
fn align_up(offset: usize, align: usize) -> Option<usize> {
    let mask = align.checked_sub(1)?;
    offset.checked_add(mask).map(|v| v & !mask)
}

/// Whether two positive-extent copy regions overlap in destination image space.
fn copies_overlap(a: &vk::BufferImageCopy, b: &vk::BufferImageCopy) -> bool {
    let ax0 = i64::from(a.image_offset.x);
    let ay0 = i64::from(a.image_offset.y);
    let ax1 = ax0 + i64::from(a.image_extent.width);
    let ay1 = ay0 + i64::from(a.image_extent.height);

    let bx0 = i64::from(b.image_offset.x);
    let by0 = i64::from(b.image_offset.y);
    let bx1 = bx0 + i64::from(b.image_extent.width);
    let by1 = by0 + i64::from(b.image_extent.height);

    ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1
}

impl VulkanRenderer {
    pub(crate) fn allocate_upload_texture(
        &self,
        width: u32,
        height: u32,
        format: Fourcc,
        flipped: bool,
    ) -> Result<VulkanTexture, Error> {
        let image = Image::allocate(&self.device, width, height, format)?;
        Ok(VulkanTexture {
            image: std::sync::Arc::new(image),
            flipped,
            uploadable: true,
            description: crate::color::Description::default(),
            tonemap: crate::color::TonemapMode::default(),
        })
    }

    /// Return the reusable scratch staging buffer, allocating or growing it so
    /// it can hold at least `needed` bytes.
    fn ensure_upload_staging(
        &mut self,
        needed: vk::DeviceSize,
    ) -> Result<&mut crate::staging::Staging, Error> {
        let needs_alloc = match self.upload_staging.as_ref() {
            Some(staging) => staging.size() < needed,
            None => true,
        };
        if needs_alloc {
            let capacity = match self.upload_staging.as_ref() {
                Some(old) => needed.max(old.size().saturating_mul(2)),
                None => needed,
            };
            // Drop the previous buffer before allocating its replacement so
            // peak host-visible memory does not double during growth.
            self.upload_staging = None;
            let mut staging = crate::staging::Staging::new(&self.device, capacity)?;
            staging.set_wait_on_drop(false);
            self.upload_staging = Some(staging);
            #[cfg(test)]
            {
                self.upload_staging_allocs += 1;
            }
        }
        Ok(self
            .upload_staging
            .as_mut()
            .expect("upload staging buffer allocated above"))
    }

    /// Copy CPU pixels into an image this renderer owns.
    ///
    /// Packs only the dirty `region` rows into the reusable scratch staging
    /// buffer starting at offset 0, submits, and waits on that slot's fence
    /// before returning so the scratch buffer is immediately reusable.
    fn upload(
        &mut self,
        texture: &VulkanTexture,
        data: &[u8],
        region: Rectangle<i32, BufferCoord>,
        from_layout: vk::ImageLayout,
    ) -> Result<(), Error> {
        let image = &texture.image;
        let bpp = format::bytes_per_pixel(image.fourcc()).ok_or_else(|| {
            Error::Unsupported(format!(
                "{:?} does not have a linear per-pixel upload layout",
                image.fourcc()
            ))
        })?;
        let stride = (image.width() as usize)
            .checked_mul(bpp)
            .ok_or_else(|| Error::Unsupported("texture stride overflows".to_owned()))?;
        self.upload_regions(texture, data, 0, stride, &[region], from_layout)
    }

    /// Upload one or more regions from a strided CPU buffer (`data` starting at
    /// `src_base_offset` with `stride` bytes per row) into `texture` using the
    /// reusable scratch staging buffer.
    pub(crate) fn upload_regions(
        &mut self,
        texture: &VulkanTexture,
        data: &[u8],
        src_base_offset: usize,
        stride: usize,
        regions: &[Rectangle<i32, BufferCoord>],
        from_layout: vk::ImageLayout,
    ) -> Result<(), Error> {
        let image = &texture.image;
        let bpp = format::bytes_per_pixel(image.fourcc()).ok_or_else(|| {
            Error::Unsupported(format!(
                "{:?} does not have a linear per-pixel upload layout",
                image.fourcc()
            ))
        })?;
        let packed_row = (image.width() as usize)
            .checked_mul(bpp)
            .ok_or_else(|| Error::Unsupported("texture stride overflows".to_owned()))?;
        if stride < packed_row {
            return Err(Error::Unsupported(format!(
                "upload stride {stride} is narrower than a {packed_row}-byte row"
            )));
        }
        let full_packed_bytes = packed_row
            .checked_mul(image.height() as usize)
            .ok_or_else(|| Error::Unsupported("texture size overflows".to_owned()))?;
        let needed = if image.height() == 0 {
            src_base_offset
        } else {
            stride
                .checked_mul(image.height() as usize - 1)
                .and_then(|rows| rows.checked_add(packed_row))
                .and_then(|total| src_base_offset.checked_add(total))
                .ok_or_else(|| Error::Unsupported("texture size overflows".to_owned()))?
        };
        if data.len() < needed {
            // The trait says too small is an error and beyond is truncated.
            return Err(Error::Unsupported(format!(
                "{} bytes of pixels for a {}x{} texture that needs {needed}",
                data.len(),
                image.width(),
                image.height()
            )));
        }
        if regions.is_empty() {
            return Ok(());
        }

        // Validate every region and compute its packed staging placement.
        // Vulkan requires `bufferOffset` to be a multiple of the texel block
        // size and 4; all supported single-plane formats have power-of-two bpp.
        let align = bpp.max(4);
        let mut plan: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(regions.len());
        let mut copies: Vec<vk::BufferImageCopy> = Vec::with_capacity(regions.len());
        let mut staged_total: usize = 0;

        for &region in regions {
            if region.loc.x < 0 || region.loc.y < 0 {
                return Err(Error::Unsupported(format!(
                    "region {region:?} has a negative origin"
                )));
            }
            let (x, y) = (region.loc.x, region.loc.y);
            let (w, h) = (region.size.w.max(0) as u32, region.size.h.max(0) as u32);
            if w == 0 || h == 0 {
                return Err(Error::Unsupported("an empty upload region".to_owned()));
            }
            let end_x = (x as u32)
                .checked_add(w)
                .ok_or_else(|| Error::Unsupported(format!("region {region:?} overflows")))?;
            let end_y = (y as u32)
                .checked_add(h)
                .ok_or_else(|| Error::Unsupported(format!("region {region:?} overflows")))?;
            if end_x > image.width() || end_y > image.height() {
                return Err(Error::Unsupported(format!(
                    "region {region:?} is outside the {}x{} texture",
                    image.width(),
                    image.height()
                )));
            }

            let row_bytes = (w as usize)
                .checked_mul(bpp)
                .ok_or_else(|| Error::Unsupported("upload row size overflows".to_owned()))?;
            let region_bytes = row_bytes
                .checked_mul(h as usize)
                .ok_or_else(|| Error::Unsupported("upload region size overflows".to_owned()))?;
            let src_offset = (y as usize)
                .checked_mul(stride)
                .and_then(|row| {
                    (x as usize)
                        .checked_mul(bpp)
                        .and_then(|col| row.checked_add(col))
                })
                .and_then(|off| src_base_offset.checked_add(off))
                .ok_or_else(|| Error::Unsupported("upload buffer offset overflows".to_owned()))?;
            let dst_offset = align_up(staged_total, align)
                .ok_or_else(|| Error::Unsupported("staging buffer offset overflows".to_owned()))?;
            staged_total = dst_offset
                .checked_add(region_bytes)
                .ok_or_else(|| Error::Unsupported("staging buffer size overflows".to_owned()))?;

            plan.push((dst_offset, src_offset, row_bytes, h as usize));
            copies.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(dst_offset as vk::DeviceSize)
                    // Zero means tightly packed to this region's image_extent.
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_offset(vk::Offset3D { x, y, z: 0 })
                    .image_extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    }),
            );
        }

        // When multiple damaged regions together exceed a full frame, a single
        // whole-image upload uses less staging memory and avoids overlaps.
        if copies.len() > 1 && staged_total >= full_packed_bytes {
            plan.clear();
            copies.clear();
            plan.push((0, src_base_offset, packed_row, image.height() as usize));
            copies.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(0)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                    .image_extent(vk::Extent3D {
                        width: image.width(),
                        height: image.height(),
                        depth: 1,
                    }),
            );
            staged_total = full_packed_bytes;
        }

        let staging = self.ensure_upload_staging(staged_total as vk::DeviceSize)?;
        for (dst_offset, src_offset, row_bytes, height) in plan {
            staging.write_rows_at(dst_offset, data, src_offset, stride, row_bytes, height)?;
        }
        let staging_handle = staging.handle();

        // Check if any destination regions overlap: Vulkan forbids overlapping
        // destination regions within a single `vkCmdCopyBufferToImage`.
        let mut has_overlap = false;
        'outer: for i in 0..copies.len() {
            for j in (i + 1)..copies.len() {
                if copies_overlap(&copies[i], &copies[j]) {
                    has_overlap = true;
                    break 'outer;
                }
            }
        }

        let buffer = self.commands.begin()?;
        let handle = self.device.handle();

        // When updating an existing texture that a still-in-flight frame slot
        // may be sampling, wait for prior fragment/transfer stages before
        // transitioning to TRANSFER_DST_OPTIMAL.
        let src_stage = if from_layout == vk::ImageLayout::UNDEFINED {
            vk::PipelineStageFlags::TOP_OF_PIPE
        } else {
            vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::TRANSFER
        };
        let to_transfer = image.transition(
            from_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
        );
        let to_shader = image.transition(
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
        );

        unsafe {
            handle.cmd_pipeline_barrier(
                buffer,
                src_stage,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_transfer],
            );
            if !has_overlap {
                handle.cmd_copy_buffer_to_image(
                    buffer,
                    staging_handle,
                    image.handle(),
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copies,
                );
            } else {
                let write_order = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
                for (i, copy) in copies.iter().enumerate() {
                    if i > 0 {
                        handle.cmd_pipeline_barrier(
                            buffer,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[write_order],
                            &[],
                            &[],
                        );
                    }
                    handle.cmd_copy_buffer_to_image(
                        buffer,
                        staging_handle,
                        image.handle(),
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        std::slice::from_ref(copy),
                    );
                }
            }
            handle.cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_shader],
            );
        }

        if let Some(staging) = self.upload_staging.as_mut() {
            staging.set_wait_on_drop(true);
        }
        self.commands.submit_unsignaled()?;
        self.commands.wait(std::time::Duration::from_secs(5))?;
        if let Some(staging) = self.upload_staging.as_mut() {
            staging.set_wait_on_drop(false);
        }
        Ok(())
    }

    #[cfg(test)]
    fn upload_staging_info(&self) -> Option<(vk::Buffer, vk::DeviceSize)> {
        self.upload_staging
            .as_ref()
            .map(|staging| (staging.handle(), staging.size()))
    }
}

/// Pixels downloaded from the GPU, still in the buffer they landed in.
///
/// Held rather than copied out: the memory is host-visible and already
/// mapped, so `map_texture` hands back a slice of it directly.
pub struct VulkanMapping {
    buffer: crate::staging::SynchronizedStaging,
    width: u32,
    height: u32,
    fourcc: Fourcc,
    /// Bytes actually occupied, which is less than the buffer where the
    /// allocator rounded the size up.
    len: usize,
}

impl std::fmt::Debug for VulkanMapping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanMapping")
            .field("size", &(self.width, self.height))
            .field("format", &self.fourcc)
            .finish()
    }
}

impl Texture for VulkanMapping {
    fn width(&self) -> u32 {
        self.width
    }

    fn height(&self) -> u32 {
        self.height
    }

    fn format(&self) -> Option<Fourcc> {
        Some(self.fourcc)
    }
}

impl smithay::backend::renderer::TextureMapping for VulkanMapping {
    fn flipped(&self) -> bool {
        // The copy reads rows in image order, so what comes out is the same
        // way up as what went in.
        false
    }
}

impl ExportMem for VulkanRenderer {
    type TextureMapping = VulkanMapping;

    fn copy_framebuffer(
        &mut self,
        target: &Self::Framebuffer<'_>,
        region: Rectangle<i32, BufferCoord>,
        format: Fourcc,
    ) -> Result<Self::TextureMapping, Self::Error> {
        let image = target.image.clone();
        self.download(&image, region, format, vk::ImageLayout::GENERAL)
    }

    fn copy_texture(
        &mut self,
        texture: &Self::TextureId,
        region: Rectangle<i32, BufferCoord>,
        format: Fourcc,
    ) -> Result<Self::TextureMapping, Self::Error> {
        let image = texture.image.clone();
        self.download(
            &image,
            region,
            format,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
    }

    fn can_read_texture(&mut self, texture: &Self::TextureId) -> Result<bool, Self::Error> {
        // An imported dmabuf is created without TRANSFER_SRC, because asking
        // for it can make a modifier that would otherwise work be refused.
        Ok(texture.image.is_readable())
    }

    fn map_texture<'a>(
        &mut self,
        texture_mapping: &'a Self::TextureMapping,
    ) -> Result<&'a [u8], Self::Error> {
        Ok(&texture_mapping.buffer.read()[..texture_mapping.len])
    }
}

impl VulkanRenderer {
    /// Copy part of an image back into host memory.
    ///
    /// Waits for the copy: the caller is handed a slice, so there is nowhere
    /// to put a fence. Read-back is a screenshot or a screencopy request
    /// rather than something on the frame path, so the stall is in the right
    /// place.
    fn download(
        &mut self,
        image: &Image,
        region: Rectangle<i32, BufferCoord>,
        format: Fourcc,
        from_layout: vk::ImageLayout,
    ) -> Result<VulkanMapping, Error> {
        if !image.is_readable() {
            return Err(Error::Unsupported(
                "this image was imported without transfer support and cannot be read back"
                    .to_owned(),
            ));
        }
        // Converting formats during the copy would mean a shader pass. The
        // trait permits refusing, and a caller asking for the format the
        // texture already has is the case that matters.
        if format != image.fourcc() {
            return Err(Error::Unsupported(format!(
                "cannot convert {:?} to {format:?} while copying",
                image.fourcc()
            )));
        }

        let bpp = format::bytes_per_pixel(image.fourcc()).ok_or_else(|| {
            Error::Unsupported(format!(
                "{:?} does not have a linear per-pixel download layout",
                image.fourcc()
            ))
        })?;
        if region.loc.x < 0 || region.loc.y < 0 {
            return Err(Error::Unsupported(format!(
                "region {region:?} has a negative origin"
            )));
        }
        let (x, y) = (region.loc.x, region.loc.y);
        let (w, h) = (region.size.w.max(0) as u32, region.size.h.max(0) as u32);
        if w == 0 || h == 0 {
            return Err(Error::Unsupported("an empty copy region".to_owned()));
        }
        let end_x = (x as u32)
            .checked_add(w)
            .ok_or_else(|| Error::Unsupported(format!("region {region:?} overflows")))?;
        let end_y = (y as u32)
            .checked_add(h)
            .ok_or_else(|| Error::Unsupported(format!("region {region:?} overflows")))?;
        if end_x > image.width() || end_y > image.height() {
            return Err(Error::Unsupported(format!(
                "region {region:?} is outside the {}x{} image",
                image.width(),
                image.height()
            )));
        }

        // Tightly packed: the mapping's stride is `width * bpp`, which is what
        // `map_texture`'s caller assumes.
        let len = (w as usize)
            .checked_mul(h as usize)
            .and_then(|pixels| pixels.checked_mul(bpp))
            .ok_or_else(|| Error::Unsupported("copy region size overflows".to_owned()))?;
        let mut buffer = crate::staging::Staging::new(&self.device, len as vk::DeviceSize)?;

        let command = self.commands.begin()?;
        let handle = self.device.handle();

        // A framebuffer released by `Frame::finish` (or freshly bound) is owned
        // by `VK_QUEUE_FAMILY_FOREIGN_EXT`; acquire before copying and release
        // back to `FOREIGN_EXT` so scanout/external consumers see valid
        // ownership afterwards.
        let was_foreign = image.take_foreign();
        let to_src = if was_foreign {
            image.acquire_foreign_barrier(
                from_layout,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
            )
        } else {
            image.transition(
                from_layout,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_READ,
            )
        };
        // Put it back, because a copy must not be destructive: the framebuffer
        // may be scanned out and the texture may be drawn again.
        let restore = if was_foreign {
            image.release_barrier_with(
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                from_layout,
                vk::AccessFlags::TRANSFER_READ,
            )
        } else {
            image.transition(
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                from_layout,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::empty(),
            )
        };

        let copy = vk::BufferImageCopy::default()
            .buffer_offset(0)
            // Zero means tightly packed to the image extent.
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D { x, y, z: 0 })
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            });

        unsafe {
            handle.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src],
            );
            handle.cmd_copy_image_to_buffer(
                command,
                image.handle(),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer.handle(),
                &[copy],
            );
            handle.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[restore],
            );
        }

        self.commands.submit_unsignaled()?;
        self.commands.wait(std::time::Duration::from_secs(5))?;
        // The transfer fence already signalled; dropping this mapping does not
        // need a full device_wait_idle() that would stall unrelated frames.
        buffer.set_wait_on_drop(false);
        // SAFETY: this buffer was the destination of the submission waited on
        // immediately above. It has not been shared, and the synchronized
        // wrapper exposes no handle through which later GPU work could be
        // submitted while its bytes are borrowed.
        let buffer = unsafe { buffer.into_synchronized_unchecked() };

        Ok(VulkanMapping {
            buffer,
            width: w,
            height: h,
            fourcc: format,
            len,
        })
    }
}

impl Bind<Dmabuf> for VulkanRenderer {
    fn bind<'a>(&mut self, target: &'a mut Dmabuf) -> Result<Self::Framebuffer<'a>, Self::Error> {
        let image = match self
            .targets
            .iter()
            .find(|(weak, _)| weak.upgrade().as_ref() == Some(target))
        {
            Some((_, image)) => image.clone(),
            None => {
                self.reap();
                let image =
                    std::sync::Arc::new(Image::import(&self.device, target, Purpose::Render)?);
                self.targets.push((target.weak(), image.clone()));
                image
            }
        };

        Ok(VulkanFramebuffer {
            image,
            _borrow: std::marker::PhantomData,
        })
    }

    fn supported_formats(&self) -> Option<smithay::backend::allocator::format::FormatSet> {
        // Renderable rather than sampleable: these are the formats an output
        // buffer may use.
        Some(
            format::COMMON_FORMATS
                .iter()
                .flat_map(|&code| {
                    format::modifiers(self.device.physical(), code)
                        .into_iter()
                        .filter(|s| s.rendering && s.planes == 1)
                        .map(move |s| Format {
                            code,
                            modifier: s.modifier,
                        })
                })
                .collect(),
        )
    }
}

impl smithay::backend::renderer::Offscreen<Dmabuf> for VulkanRenderer {
    fn create_buffer(
        &mut self,
        format: Fourcc,
        size: Size<i32, BufferCoord>,
    ) -> Result<Dmabuf, Self::Error> {
        // Renderable modifiers only: the whole point of an offscreen buffer is
        // that something will be drawn into it.
        let modifiers: Vec<_> = format::modifiers(self.device.physical(), format)
            .into_iter()
            .filter(|s| s.rendering && s.planes == 1)
            .map(|s| s.modifier)
            .collect();
        if modifiers.is_empty() {
            return Err(Error::Unsupported(format!(
                "{format:?} cannot be rendered into on {}",
                self.device.name()
            )));
        }

        let allocator = self.allocator.as_mut().ok_or_else(|| {
            Error::Unsupported(
                "this renderer was built without an allocator; use VulkanRenderer::with_allocator"
                    .to_owned(),
            )
        })?;
        Ok(allocator.allocate(
            size.w.max(0) as u32,
            size.h.max(0) as u32,
            format,
            &modifiers,
        )?)
    }
}

impl smithay::backend::renderer::Blit for VulkanRenderer {
    fn blit(
        &mut self,
        from: &Self::Framebuffer<'_>,
        to: &mut Self::Framebuffer<'_>,
        src: Rectangle<i32, Physical>,
        dst: Rectangle<i32, Physical>,
        filter: TextureFilter,
    ) -> Result<SyncPoint, Self::Error> {
        let source = from.image.clone();
        let target = to.image.clone();

        if std::sync::Arc::ptr_eq(&source, &target) {
            // Reading and writing one image in a single blit is undefined, and
            // the trait lists it as a failure.
            return Err(Error::Unsupported(
                "the source and destination framebuffers are the same image".to_owned(),
            ));
        }
        if !source.is_readable() {
            return Err(Error::Unsupported(
                "the source framebuffer's modifier does not support being copied from".to_owned(),
            ));
        }
        if !target.is_writable() {
            return Err(Error::Unsupported(
                "the destination framebuffer's modifier does not support being copied into"
                    .to_owned(),
            ));
        }
        let [src_start, src_end] =
            validate_blit_rect("source", src, source.width(), source.height())?;
        let [dst_start, dst_end] =
            validate_blit_rect("destination", dst, target.width(), target.height())?;

        let command = self.commands.begin()?;
        let handle = self.device.handle();

        // Both start in GENERAL, which is where release_barrier leaves an
        // image and where an externally written one is. Acquire from
        // `VK_QUEUE_FAMILY_FOREIGN_EXT` whenever foreign, and release back
        // afterwards so external readers (e.g. screencopy or KMS) observe
        // completed transfers and valid ownership.
        let src_foreign = source.take_foreign();
        let dst_foreign = target.take_foreign();
        let to_src = if src_foreign {
            source.acquire_foreign_barrier(
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
            )
        } else {
            source.transition(
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_READ,
            )
        };
        let to_dst = if dst_foreign {
            target.acquire_foreign_barrier(
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
            )
        } else {
            target.transition(
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
            )
        };
        // Put both back: a blit must leave the source intact and the
        // destination usable by whoever holds it.
        let restore_src = if src_foreign {
            source.release_barrier_with(
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::TRANSFER_READ,
            )
        } else {
            source.transition(
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::empty(),
            )
        };
        let restore_dst = target.release_barrier_with(
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::TRANSFER_WRITE,
        );

        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let region = vk::ImageBlit::default()
            .src_subresource(layers)
            .src_offsets([src_start, src_end])
            .dst_subresource(layers)
            .dst_offsets([dst_start, dst_end]);

        // vkCmdBlitImage scales, which is the reason to use it over a plain
        // copy: the sizes are allowed to differ.
        let filter = match filter {
            TextureFilter::Linear => vk::Filter::LINEAR,
            TextureFilter::Nearest => vk::Filter::NEAREST,
        };

        unsafe {
            handle.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src, to_dst],
            );
            handle.cmd_blit_image(
                command,
                source.handle(),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                target.handle(),
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
                filter,
            );
            handle.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[restore_src, restore_dst],
            );
        }
        self.commands.submit()?;

        match self.commands.export_fence() {
            Ok(Some(fd)) => Ok(SyncPoint::from(crate::sync::SyncFile::new(fd))),
            Ok(None) => Ok(SyncPoint::signaled()),
            Err(_) => {
                self.commands.wait(std::time::Duration::from_secs(5))?;
                Ok(SyncPoint::signaled())
            }
        }
    }
}

/// Validate a `vkCmdBlitImage` rectangle against `width`×`height` without
/// overflowing `i32` endpoints.
fn validate_blit_rect(
    role: &str,
    rect: Rectangle<i32, Physical>,
    width: u32,
    height: u32,
) -> Result<[vk::Offset3D; 2], Error> {
    if rect.loc.x < 0 || rect.loc.y < 0 || rect.size.w <= 0 || rect.size.h <= 0 {
        return Err(Error::Unsupported(format!(
            "{role} blit rectangle {rect:?} has non-positive size or negative origin"
        )));
    }
    let end_x = i64::from(rect.loc.x) + i64::from(rect.size.w);
    let end_y = i64::from(rect.loc.y) + i64::from(rect.size.h);
    if end_x > i64::from(width) || end_y > i64::from(height) {
        return Err(Error::Unsupported(format!(
            "{role} blit rectangle {rect:?} exceeds {width}x{height} image bounds"
        )));
    }
    Ok([
        vk::Offset3D {
            x: rect.loc.x,
            y: rect.loc.y,
            z: 0,
        },
        vk::Offset3D {
            x: end_x as i32,
            y: end_y as i32,
            z: 1,
        },
    ])
}

/// Translate `rect` by `origin` and intersect with `bounds` using `i64`
/// endpoints so extreme damage values cannot overflow `i32`.
fn translate_and_clip_rect(
    rect: Rectangle<i32, Physical>,
    origin: smithay::utils::Point<i32, Physical>,
    bounds: Rectangle<i32, Physical>,
) -> Option<Rectangle<i32, Physical>> {
    if rect.size.w <= 0 || rect.size.h <= 0 || bounds.size.w <= 0 || bounds.size.h <= 0 {
        return None;
    }
    let rx0 = i64::from(rect.loc.x) + i64::from(origin.x);
    let ry0 = i64::from(rect.loc.y) + i64::from(origin.y);
    let rx1 = rx0 + i64::from(rect.size.w);
    let ry1 = ry0 + i64::from(rect.size.h);

    let bx0 = i64::from(bounds.loc.x);
    let by0 = i64::from(bounds.loc.y);
    let bx1 = bx0 + i64::from(bounds.size.w);
    let by1 = by0 + i64::from(bounds.size.h);

    let x0 = rx0.max(bx0);
    let y0 = ry0.max(by0);
    let x1 = rx1.min(bx1);
    let y1 = ry1.min(by1);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(Rectangle::new(
        (x0 as i32, y0 as i32).into(),
        ((x1 - x0) as i32, (y1 - y0) as i32).into(),
    ))
}

/// Intersect two physical rectangles without overflowing `i32` endpoints,
/// returning `None` when the intersection is empty.
fn clip_physical_rect(
    rect: Rectangle<i32, Physical>,
    bounds: Rectangle<i32, Physical>,
) -> Option<Rectangle<i32, Physical>> {
    translate_and_clip_rect(rect, (0, 0).into(), bounds)
}

/// A frame in progress.
pub struct VulkanFrame<'frame, 'buffer> {
    renderer: &'frame mut VulkanRenderer,
    framebuffer: &'frame mut VulkanFramebuffer<'buffer>,
    /// The framebuffer, in pixels: the size `Renderer::render` was given, which
    /// is what GLES sets its viewport to before it looks at the transform.
    output_size: Size<i32, Physical>,
    /// The same framebuffer as the desktop sees it — `output_size` with the
    /// transform applied, so portrait on a screen rotated 90 degrees. Every
    /// rectangle a caller hands in is in this space: it is what
    /// `Frame::output_size` reports and what Smithay's damage tracker lays
    /// elements out against.
    logical_size: Size<i32, Physical>,
    /// The output transform this frame was begun with. Every position map is
    /// built through it, so a rotated display needs nothing else.
    transform: Transform,
    /// Scratch scissor list borrowed from `renderer.scratch_scissors` and
    /// returned on drop so draw calls do not heap-allocate per draw.
    scissors: Vec<Rectangle<i32, Physical>>,
    finished: bool,
}

impl std::fmt::Debug for VulkanFrame<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanFrame")
            .field("output_size", &self.output_size)
            .finish()
    }
}

impl<'frame, 'buffer> VulkanFrame<'frame, 'buffer> {
    fn begin(
        renderer: &'frame mut VulkanRenderer,
        framebuffer: &'frame mut VulkanFramebuffer<'buffer>,
        output_size: Size<i32, Physical>,
        transform: Transform,
    ) -> Result<Self, Error> {
        if output_size.w <= 0 || output_size.h <= 0 {
            return Err(Error::Unsupported(format!(
                "output size must be positive, got {output_size:?}"
            )));
        }
        let target = &framebuffer.image;
        let buffer = renderer.commands.begin()?;
        let handle = renderer.device.handle();

        // The target may still be owned by whoever allocated it, or written by
        // an earlier pipelined slot on this queue.
        let acquire = target.acquire_barrier(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        unsafe {
            handle.cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[acquire],
            );
        }

        // LOAD rather than CLEAR: Smithay clears explicitly through
        // `Frame::clear`, and damage-tracked rendering depends on what was
        // already there surviving.
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(target.view())
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: target.width(),
                height: target.height(),
            },
        };
        let attachments = [attachment];
        let rendering = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&attachments);

        unsafe {
            renderer
                .device
                .dynamic_rendering()
                .cmd_begin_rendering(buffer, &rendering);
            handle.cmd_set_viewport(
                buffer,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: target.width() as f32,
                    height: target.height() as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            handle.cmd_set_scissor(buffer, 0, &[area]);
        }

        let scissors = std::mem::take(&mut renderer.scratch_scissors);
        Ok(Self {
            renderer,
            framebuffer,
            output_size,
            logical_size: transform.transform_size(output_size),
            transform,
            scissors,
            finished: false,
        })
    }

    fn command_buffer(&self) -> vk::CommandBuffer {
        self.renderer.commands.buffer()
    }

    /// Populate `self.scissors` with framebuffer-space scissor rectangles for
    /// `damage` within `dst`, reusing its allocation across draw calls.
    ///
    /// The damage rectangles handed to `draw_solid` and
    /// `render_texture_from_to` are relative to `dst`, not to the
    /// framebuffer — Smithay's own GLES renderer translates by `dst.loc` and
    /// constrains to `dst.size` before using them (`gles/mod.rs:2756`).
    /// Treating them as framebuffer coordinates is right only while `dst.loc`
    /// is zero, which it is for every element that starts at the output's own
    /// origin. The shell does not: it is one buffer across the whole layout,
    /// so on the second monitor it is drawn at minus that monitor's position
    /// and every damage rectangle lands a screen's width outside the
    /// framebuffer. Nothing is drawn and the output shows the clear colour.
    fn fill_scissors_within(
        &mut self,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
    ) {
        // No damage means nothing to draw, which is how Smithay's own renderer
        // reads it (`gles/mod.rs:2452`). Treating it as "the whole
        // destination" instead is not the safe direction it looks: the clear
        // goes through here too, and a clear with no damage then wipes the
        // output every frame. With a nearly fullscreen opaque window there is
        // frequently nothing to clear, so the desktop is erased and only what
        // was damaged that frame is drawn back.
        self.scissors.clear();
        let target = &self.framebuffer.image;
        let bounds = Rectangle::from_size(Size::from((
            target.width().min(i32::MAX as u32) as i32,
            target.height().min(i32::MAX as u32) as i32,
        )));
        let output_size = self.output_size;
        let transform = self.transform;
        self.scissors.extend(damage.iter().filter_map(|rect| {
            let clipped = translate_and_clip_rect(*rect, dst.loc, dst)?;
            let fb = crate::transform::framebuffer_rect(clipped, output_size, transform);
            clip_physical_rect(fb, bounds)
        }));
    }

    /// Set the one scissor the pipeline has (`None` resets to the full target).
    ///
    /// `scissor_count` is 1, so `cmd_set_scissor` with an array sets registers
    /// the pipeline never reads: everything after the first rectangle is
    /// silently ignored, and the geometry it was meant to clip is simply not
    /// drawn. Damage arrives as several rectangles the moment a window sits in
    /// front of something — the region around it is a frame, not a box — so
    /// the caller draws once per rectangle instead.
    fn set_scissor(&self, rect: Option<Rectangle<i32, Physical>>) {
        let scissor = match rect {
            None => {
                let target = &self.framebuffer.image;
                vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: target.width(),
                        height: target.height(),
                    },
                }
            }
            Some(r) => vk::Rect2D {
                offset: vk::Offset2D {
                    x: r.loc.x.max(0),
                    y: r.loc.y.max(0),
                },
                extent: vk::Extent2D {
                    width: r.size.w.max(0) as u32,
                    height: r.size.h.max(0) as u32,
                },
            },
        };
        unsafe {
            self.renderer
                .device
                .handle()
                .cmd_set_scissor(self.command_buffer(), 0, &[scissor]);
        }
    }

    /// Open the dynamic rendering pass for the bound target.
    ///
    /// Split out of `begin` because `blit_to` has to close and reopen it: a
    /// transfer is not allowed inside a render pass, and the capture a
    /// background blur needs happens in the middle of one.
    fn begin_rendering(&self) {
        let target = &self.framebuffer.image;
        let handle = self.renderer.device.handle();
        let buffer = self.command_buffer();

        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(target.view())
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: target.width(),
                height: target.height(),
            },
        };
        let attachments = [attachment];
        let rendering = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&attachments);
        unsafe {
            self.renderer
                .device
                .dynamic_rendering()
                .cmd_begin_rendering(buffer, &rendering);
            handle.cmd_set_viewport(
                buffer,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: target.width() as f32,
                    height: target.height() as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            handle.cmd_set_scissor(buffer, 0, &[area]);
        }
    }

    fn end_rendering(&self) {
        let buffer = self.command_buffer();
        unsafe {
            self.renderer
                .device
                .dynamic_rendering()
                .cmd_end_rendering(buffer);
        }
    }

    /// Copy the current target into an offscreen buffer, downsampled.
    ///
    /// This is the capture half of the background blur: the effect draws after
    /// the surfaces behind it and before the surface itself, so what it needs
    /// is a copy of the framebuffer as it stands. `src` and `dst` are allowed
    /// to differ in size, and do: the blur samples a quarter-resolution
    /// texture so its cost does not grow with the output.
    ///
    /// The transfer is not allowed inside a render pass, so the pass is closed
    /// and reopened around it; `LOAD` on the way back in keeps everything
    /// drawn so far. The destination is left in `GENERAL`, which is where the
    /// blur draw samples it from and where the next capture expects it.
    pub fn capture_to(
        &mut self,
        target: &mut Dmabuf,
        src: Rectangle<i32, Physical>,
        dst: Rectangle<i32, Physical>,
        filter: TextureFilter,
    ) -> Result<std::sync::Arc<Image>, Error> {
        let destination = self.renderer.bind(target)?;
        let source = self.framebuffer.image.clone();
        let to = destination.image.clone();
        if std::sync::Arc::ptr_eq(&source, &to) {
            return Err(Error::Unsupported(
                "a frame cannot be captured onto itself".to_owned(),
            ));
        }
        if !source.is_readable() {
            return Err(Error::Unsupported(
                "the framebuffer's modifier does not support being copied from".to_owned(),
            ));
        }
        if !to.is_writable() {
            return Err(Error::Unsupported(
                "the capture target's modifier does not support being written".to_owned(),
            ));
        }
        if !to.is_sampleable() {
            return Err(Error::Unsupported(
                "the capture target's modifier does not support being sampled".to_owned(),
            ));
        }
        let [src_start, src_end] =
            validate_blit_rect("source", src, source.width(), source.height())?;
        let [dst_start, dst_end] = validate_blit_rect("capture", dst, to.width(), to.height())?;

        self.end_rendering();

        let handle = self.renderer.device.handle();
        let buffer = self.command_buffer();
        let to_src = source.transition(
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
        // Acquire a newly imported capture target from the foreign queue; if
        // this scratch buffer was already sampled by an earlier blur in this
        // frame, synchronize against prior fragment shader reads before writing.
        let to_dst = if to.take_foreign() {
            to.acquire_foreign_barrier(
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
            )
        } else {
            to.transition(
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::SHADER_READ,
                vk::AccessFlags::TRANSFER_WRITE,
            )
        };
        let restore_src = source.transition(
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        );
        let restore_dst = to.transition(
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
        );

        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let region = vk::ImageBlit::default()
            .src_subresource(layers)
            .src_offsets([src_start, src_end])
            .dst_subresource(layers)
            .dst_offsets([dst_start, dst_end]);
        let filter = match filter {
            TextureFilter::Linear => vk::Filter::LINEAR,
            TextureFilter::Nearest => vk::Filter::NEAREST,
        };

        unsafe {
            handle.cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src, to_dst],
            );
            handle.cmd_blit_image(
                buffer,
                source.handle(),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                to.handle(),
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
                filter,
            );
            handle.cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[restore_src, restore_dst],
            );
        }

        self.begin_rendering();
        Ok(to)
    }

    /// Draw a captured texture back through the nine-tap blur.
    ///
    /// `texture` is the target [`Self::capture_to`] wrote, which is in
    /// `GENERAL` layout and already downsampled. The shader applies `alpha`,
    /// so a translucent surface's blur fades with it.
    pub fn draw_background_blur(
        &mut self,
        texture: &Image,
        src: Rectangle<f64, BufferCoord>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        alpha: f32,
    ) -> Result<(), Error> {
        self.fill_scissors_within(dst, damage);
        if self.scissors.is_empty() {
            return Ok(());
        }

        let position = crate::transform::position(dst, self.output_size, self.transform);
        // The capture texture holds framebuffer pixels, which are already in
        // `self.transform` orientation. Un-rotate by `self.transform.invert()`
        // when sampling so rotated and flipped outputs sample the matching
        // background pixels rather than drawing the blur sideways.
        let texcoord = crate::transform::texture(
            src,
            (texture.width() as f64, texture.height() as f64),
            self.transform.invert(),
            false,
        );
        let push = crate::pipeline::Push::new(position, texcoord, [1.0, 1.0, 1.0, 1.0], alpha);

        let target_format = self.framebuffer.image.format();
        // The captured background came from the current framebuffer, whose
        // surfaces and solids already passed through the output's colour cube
        // when they were drawn. Applying the LUT a second time here would
        // double-correct blurred regions.
        let pipeline = self
            .renderer
            .pipelines
            .get(target_format, crate::pipeline::Kind::Blur)?;
        let layout = self.renderer.pipelines.layout();
        let sampler = self.renderer.pipelines.sampler();
        let buffer = self.command_buffer();
        let handle = self.renderer.device.handle();

        let surface_info = vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(texture.view())
            // The capture leaves it here; `SHADER_READ_ONLY_OPTIMAL` would be
            // a lie the driver may or may not notice.
            .image_layout(vk::ImageLayout::GENERAL);
        self.push_descriptors(buffer, layout, Some(surface_info), None);
        unsafe {
            handle.cmd_bind_pipeline(buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
            handle.cmd_push_constants(
                buffer,
                layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                push.as_bytes(),
            );
            for &rect in &self.scissors {
                self.set_scissor(Some(rect));
                handle.cmd_draw(buffer, 4, 1, 0, 0);
            }
        }

        self.set_scissor(None);
        Ok(())
    }
}

impl<'frame, 'buffer> VulkanFrame<'frame, 'buffer> {
    /// Push the descriptors one draw needs.
    ///
    /// The surface, when the draw samples one, at binding 0; the output's
    /// colour cube at binding 1, when the renderer has one. A binding the
    /// shader does not statically use may be left undefined, which is what a
    /// solid draw does with the surface binding.
    fn push_descriptors(
        &self,
        buffer: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        surface: Option<vk::DescriptorImageInfo>,
        lut: Option<vk::DescriptorImageInfo>,
    ) {
        let mut infos = [vk::DescriptorImageInfo::default(); 2];
        let mut bindings = [0u32; 2];
        let mut count = 0;
        if let Some(info) = surface {
            infos[count] = info;
            bindings[count] = 0;
            count += 1;
        }
        if let Some(info) = lut {
            infos[count] = info;
            bindings[count] = 1;
            count += 1;
        }
        if count == 0 {
            return;
        }
        let mut writes = [vk::WriteDescriptorSet::default(); 2];
        for i in 0..count {
            writes[i] = vk::WriteDescriptorSet::default()
                .dst_binding(bindings[i])
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&infos[i]));
        }
        unsafe {
            self.renderer
                .device
                .push_descriptor()
                .cmd_push_descriptor_set(
                    buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &writes[..count],
                );
        }
    }

    /// What binding 1 needs for a cube: the renderer's sampler and the image
    /// view the upload left in shader-read layout.
    fn colour_cube(&self, view: vk::ImageView) -> vk::DescriptorImageInfo {
        vk::DescriptorImageInfo::default()
            .sampler(self.renderer.pipelines.lut_sampler())
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
    }
}

impl Frame for VulkanFrame<'_, '_> {
    type Error = Error;
    type TextureId = VulkanTexture;

    fn context_id(&self) -> ContextId<Self::TextureId> {
        self.renderer.context_id.clone()
    }

    fn clear(
        &mut self,
        color: Color32F,
        at: &[Rectangle<i32, Physical>],
    ) -> Result<(), Self::Error> {
        // Nothing to clear. Not the same as "clear everything" — see
        // `fill_scissors_within`.
        if at.is_empty() {
            return Ok(());
        }
        let whole = Rectangle::from_size(self.logical_size);
        self.fill_scissors_within(whole, at);
        if self.scissors.is_empty() {
            return Ok(());
        }

        // `Frame::clear` replaces pixels rather than alpha-blending over stale
        // framebuffer contents. Use `vkCmdClearAttachments` directly when no
        // colour LUT is active (or when clearing to transparent, where a LUT
        // draw is a no-op anyway). When a LUT is active and `color.a() < 1.0`,
        // wipe the region to transparent first so the subsequent LUT solid draw
        // replaces rather than blends.
        let use_lut = self.renderer.color_lut.is_some() && color.a() > 0.0;
        if !use_lut || color.a() < 1.0 {
            let clear_color = if use_lut {
                [0.0, 0.0, 0.0, 0.0]
            } else {
                [color.r(), color.g(), color.b(), color.a()]
            };
            let attachment = vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: 0,
                clear_value: vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: clear_color,
                    },
                },
            };
            let to_clear_rect = |r: &Rectangle<i32, Physical>| vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D {
                        x: r.loc.x,
                        y: r.loc.y,
                    },
                    extent: vk::Extent2D {
                        width: r.size.w as u32,
                        height: r.size.h as u32,
                    },
                },
                base_array_layer: 0,
                layer_count: 1,
            };
            const INLINE_CLEAR_RECTS: usize = 8;
            if self.scissors.len() <= INLINE_CLEAR_RECTS {
                let mut clear_rects = [vk::ClearRect::default(); INLINE_CLEAR_RECTS];
                for (dst, r) in clear_rects.iter_mut().zip(self.scissors.iter()) {
                    *dst = to_clear_rect(r);
                }
                unsafe {
                    self.renderer.device.handle().cmd_clear_attachments(
                        self.command_buffer(),
                        &[attachment],
                        &clear_rects[..self.scissors.len()],
                    );
                }
            } else {
                let clear_rects: Vec<vk::ClearRect> =
                    self.scissors.iter().map(to_clear_rect).collect();
                unsafe {
                    self.renderer.device.handle().cmd_clear_attachments(
                        self.command_buffer(),
                        &[attachment],
                        &clear_rects,
                    );
                }
            }
        }
        if use_lut {
            self.draw_solid(whole, at, color)?;
        }
        Ok(())
    }

    fn draw_solid(
        &mut self,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        color: Color32F,
    ) -> Result<(), Self::Error> {
        self.fill_scissors_within(dst, damage);
        if self.scissors.is_empty() {
            return Ok(());
        }

        let target_format = self.framebuffer.image.format();
        // A cube, when the output has one, is drawn through its own pipeline:
        // the ordinary one has no binding for it and must stay untouched.
        let lut = self.renderer.color_lut.as_ref().map(|lut| lut.view());
        let (pipeline, layout) = match lut {
            Some(_) => (
                self.renderer
                    .pipelines
                    .lut(target_format, crate::pipeline::Kind::Solid)?,
                self.renderer.pipelines.lut_layout(),
            ),
            None => (
                self.renderer
                    .pipelines
                    .get(target_format, crate::pipeline::Kind::Solid)?,
                self.renderer.pipelines.layout(),
            ),
        };
        let position = crate::transform::position(dst, self.output_size, self.transform);
        let push = crate::pipeline::Push::new(
            position,
            // Unused by the solid pipeline, but the block is one shape.
            crate::transform::Affine {
                a: [1.0, 0.0, 0.0, 1.0],
                b: [0.0, 0.0, 0.0, 0.0],
            },
            // Smithay's Color32F is already premultiplied.
            [color.r(), color.g(), color.b(), color.a()],
            1.0,
        );

        let buffer = self.command_buffer();
        let handle = self.renderer.device.handle();
        let lut_info = lut.map(|view| self.colour_cube(view));
        self.push_descriptors(buffer, layout, None, lut_info);
        unsafe {
            handle.cmd_bind_pipeline(buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
            handle.cmd_push_constants(
                buffer,
                layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                push.as_bytes(),
            );
            // One draw per rectangle. The pipeline declares a single scissor,
            // so setting an array of them leaves everything after the first
            // silently unclipped-to — see `set_scissor`.
            for &rect in &self.scissors {
                self.set_scissor(Some(rect));
                handle.cmd_draw(buffer, 4, 1, 0, 0);
            }
        }

        self.set_scissor(None);
        Ok(())
    }

    fn render_texture_from_to(
        &mut self,
        texture: &Self::TextureId,
        src: Rectangle<f64, BufferCoord>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        _opaque_regions: &[Rectangle<i32, Physical>],
        src_transform: Transform,
        alpha: f32,
    ) -> Result<(), Self::Error> {
        self.fill_scissors_within(dst, damage);
        if self.scissors.is_empty() {
            return Ok(());
        }

        let position = crate::transform::position(dst, self.output_size, self.transform);
        let texcoord = crate::transform::texture(
            src,
            (texture.width() as f64, texture.height() as f64),
            src_transform,
            texture.flipped,
        );
        // White tint: the texture's own colours, scaled by alpha.
        let push = crate::pipeline::Push::new(position, texcoord, [1.0, 1.0, 1.0, 1.0], alpha)
            .with_color(&texture.description, &self.renderer.output)
            .with_tonemap(texture.tonemap)
            .with_opaque(!texture.image.has_alpha());

        let target_format = self.framebuffer.image.format();
        // A YCbCr conversion bakes the matrix and range into the sampler, and
        // there is no cube variant of that chain — so video keeps the
        // parametric path and ignores the output's profile. That gap is in the
        // README rather than approximated here.
        let lut = self
            .renderer
            .color_lut
            .as_ref()
            .map(|lut| lut.view())
            .filter(|_| texture.image.ycbcr().is_none());
        // Pipeline, layout and sampler together: a YUV texture is sampled
        // through a conversion, which makes its sampler immutable in the set
        // layout and so ties all three to each other.
        let (pipeline, layout, sampler) = match lut {
            Some(_) => (
                self.renderer
                    .pipelines
                    .lut(target_format, crate::pipeline::Kind::Texture)?,
                self.renderer.pipelines.lut_layout(),
                self.renderer.pipelines.sampler(),
            ),
            None => {
                let bound = self
                    .renderer
                    .pipelines
                    .texture(target_format, &texture.image)?;
                (bound.pipeline, bound.layout, bound.sampler)
            }
        };
        let buffer = self.command_buffer();
        let handle = self.renderer.device.handle();

        let surface_info = vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(texture.image.view())
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let lut_info = lut.map(|view| self.colour_cube(view));
        self.push_descriptors(buffer, layout, Some(surface_info), lut_info);
        unsafe {
            handle.cmd_bind_pipeline(buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
            handle.cmd_push_constants(
                buffer,
                layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                push.as_bytes(),
            );
            // One draw per rectangle, as in draw_solid.
            for &rect in &self.scissors {
                self.set_scissor(Some(rect));
                handle.cmd_draw(buffer, 4, 1, 0, 0);
            }
        }

        self.set_scissor(None);
        Ok(())
    }

    fn transformation(&self) -> Transform {
        self.transform
    }

    // Returning `logical_size` from something called `output_size` is the
    // point, not a slip: see below.
    #[allow(clippy::misnamed_getters)]
    fn output_size(&self) -> Size<i32, Physical> {
        // The transformed size, as GLES reports it (`gles/mod.rs` swaps the
        // axes before storing it). A caller that clears
        // `Rectangle::from_size(frame.output_size())` on a rotated screen is
        // asking for the whole desktop, not the whole framebuffer.
        self.logical_size
    }

    fn wait(&mut self, sync: &SyncPoint) -> Result<(), Self::Error> {
        // Queued onto the submission this frame will make at finish(), so a
        // client's acquire fence delays the GPU rather than this thread.
        self.renderer.wait_for(sync)
    }

    fn finish(mut self) -> Result<SyncPoint, Self::Error> {
        self.finished = true;

        let target = &self.framebuffer.image;
        let buffer = self.command_buffer();
        let handle = self.renderer.device.handle();

        unsafe {
            self.renderer
                .device
                .dynamic_rendering()
                .cmd_end_rendering(buffer);
            let release = target.release_barrier(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
            handle.cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[release],
            );
        }
        self.renderer.commands.submit()?;

        // Hand back a fence rather than waiting for one. The caller passes the
        // fd to KMS, which waits on it in hardware — nothing on the CPU blocks
        // between submitting a frame and starting the next.
        //
        // A driver that cannot export leaves us with the CPU wait, which is
        // slower and still correct.
        match self.renderer.commands.export_fence() {
            Ok(Some(fd)) => Ok(SyncPoint::from(crate::sync::SyncFile::new(fd))),
            Ok(None) => Ok(SyncPoint::signaled()),
            Err(e) => {
                tracing::debug!("no exportable fence ({e:#}); falling back to a CPU wait");
                self.renderer
                    .commands
                    .wait(std::time::Duration::from_secs(5))?;
                Ok(SyncPoint::signaled())
            }
        }
    }
}

/// The renderer, borrowed out of a frame.
///
/// Smithay's `FrameContext` hands an effect the renderer so it can allocate and
/// bind its own targets mid-frame — which is what a background blur does. The
/// guard keeps the frame borrowed while it is held, so an effect cannot draw
/// into the frame it is reading.
pub struct VulkanFrameGuard<'a, 'frame: 'a> {
    renderer: &'a mut &'frame mut VulkanRenderer,
}

impl std::fmt::Debug for VulkanFrameGuard<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanFrameGuard").finish()
    }
}

impl AsRef<VulkanRenderer> for VulkanFrameGuard<'_, '_> {
    fn as_ref(&self) -> &VulkanRenderer {
        self.renderer
    }
}

impl AsMut<VulkanRenderer> for VulkanFrameGuard<'_, '_> {
    fn as_mut(&mut self) -> &mut VulkanRenderer {
        self.renderer
    }
}

impl<'a, 'frame: 'a, 'buffer> FrameContext<'a, 'frame, 'buffer, VulkanRenderer>
    for VulkanFrame<'frame, 'buffer>
{
    type Guard = VulkanFrameGuard<'a, 'frame>;

    fn renderer(&'a mut self) -> Self::Guard {
        VulkanFrameGuard {
            renderer: &mut self.renderer,
        }
    }
}

impl Drop for VulkanFrame<'_, '_> {
    fn drop(&mut self) {
        self.scissors.clear();
        self.renderer.scratch_scissors = std::mem::take(&mut self.scissors);
        if self.finished {
            return;
        }
        // A dropped frame has an open render pass, an unreleased render target
        // in COLOR_ATTACHMENT_OPTIMAL, and an unsubmitted command buffer. End
        // the pass and release the target back to GENERAL / FOREIGN_EXT so the
        // next frame or readback sees the expected layout and ownership.
        let target = &self.framebuffer.image;
        let buffer = self.renderer.commands.buffer();
        let handle = self.renderer.device.handle();
        unsafe {
            self.renderer
                .device
                .dynamic_rendering()
                .cmd_end_rendering(buffer);
            let release = target.release_barrier(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
            handle.cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[release],
            );
        }
        let _ = self.renderer.commands.submit_unsignaled();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{gbm_allocator, require_gpu, skip, TestGpu};

    use smithay::backend::allocator::dmabuf::{AsDmabuf, DmabufMappingMode, DmabufSyncFlags};
    use smithay::backend::allocator::{Allocator, Modifier};
    use smithay::utils::Point;

    #[test]
    fn errors_carry_their_cause() {
        let error = Error::Unsupported("output transform 90 is not implemented".to_owned());
        assert!(error.to_string().contains("transform"));
    }

    #[test]
    fn validate_blit_rect_rejects_negative_empty_and_out_of_bounds_rects() {
        assert!(validate_blit_rect(
            "src",
            Rectangle::new((0, 0).into(), (16, 16).into()),
            16,
            16
        )
        .is_ok());
        assert!(
            validate_blit_rect("src", Rectangle::new((-1, 0).into(), (4, 4).into()), 16, 16)
                .is_err()
        );
        assert!(
            validate_blit_rect("src", Rectangle::new((0, 0).into(), (0, 4).into()), 16, 16)
                .is_err()
        );
        assert!(validate_blit_rect(
            "src",
            Rectangle::new((10, 0).into(), (10, 4).into()),
            16,
            16
        )
        .is_err());
        assert!(validate_blit_rect(
            "src",
            Rectangle::new((1, 0).into(), (i32::MAX, 4).into()),
            16,
            16
        )
        .is_err());
    }

    #[test]
    fn translate_and_clip_rect_handles_extreme_damage_without_overflow() {
        let dst = Rectangle::new((-2560, 0).into(), (5120, 1440).into());
        // Full-extent Wayland damage sentinel at i32::MAX must not overflow.
        let clipped = translate_and_clip_rect(
            Rectangle::new((0, 0).into(), (i32::MAX, i32::MAX).into()),
            dst.loc,
            dst,
        );
        assert_eq!(clipped, Some(dst));

        // Extreme negative offset outside dst clips cleanly to None.
        let off = translate_and_clip_rect(
            Rectangle::new((i32::MIN, 0).into(), (100, 100).into()),
            dst.loc,
            dst,
        );
        assert_eq!(off, None);
    }

    struct Harness {
        renderer: VulkanRenderer,
        allocator: smithay::backend::allocator::gbm::GbmAllocator<std::fs::File>,
    }

    fn harness() -> Option<Harness> {
        let TestGpu { device, node } = require_gpu()?;
        let allocator = gbm_allocator(&node)?;

        let linear = |want_render: bool| {
            format::modifiers(device.physical(), Fourcc::Argb8888)
                .into_iter()
                .any(|s| {
                    s.modifier == Modifier::Linear
                        && if want_render { s.rendering } else { s.sampling }
                })
        };
        if !linear(true) || !linear(false) {
            skip("no linear ARGB8888 that is both renderable and sampleable");
            return None;
        }

        Some(Harness {
            renderer: VulkanRenderer::new(&device).expect("renderer"),
            allocator,
        })
    }

    fn buffer(
        allocator: &mut smithay::backend::allocator::gbm::GbmAllocator<std::fs::File>,
        w: u32,
        h: u32,
    ) -> Dmabuf {
        allocator
            .create_buffer(w, h, Fourcc::Argb8888, &[Modifier::Linear])
            .expect("gbm allocation")
            .export()
            .expect("export")
    }

    /// The whole of a rectangle, as damage.
    ///
    /// Damage is stated explicitly in every test rather than left empty. An
    /// empty damage list means "draw nothing" — that is what Smithay's own
    /// renderer does with it — and these tests previously relied on it meaning
    /// the opposite, which is how the compositor came to wipe its own output
    /// on every frame that had nothing to clear.
    fn all(w: i32, h: i32) -> [Rectangle<i32, Physical>; 1] {
        [Rectangle::from_size(Size::from((w, h)))]
    }

    /// One pixel as it sits in memory: B, G, R, A.
    fn pixel(buf: &Dmabuf, x: usize, y: usize) -> [u8; 4] {
        buf.sync_plane(0, DmabufSyncFlags::START | DmabufSyncFlags::READ)
            .expect("sync");
        let map = buf.map_plane(0, DmabufMappingMode::READ).expect("map");
        let stride = buf.strides().next().expect("stride") as usize;
        let bytes = unsafe { std::slice::from_raw_parts(map.ptr() as *const u8, map.length()) };
        let at = y * stride + x * 4;
        let out = [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]];
        drop(map);
        let _ = buf.sync_plane(0, DmabufSyncFlags::END | DmabufSyncFlags::READ);
        out
    }

    fn fill(buf: &Dmabuf, color: [u8; 4], w: usize, h: usize) {
        buf.sync_plane(0, DmabufSyncFlags::START | DmabufSyncFlags::WRITE)
            .expect("sync");
        let map = buf.map_plane(0, DmabufMappingMode::WRITE).expect("map");
        let stride = buf.strides().next().expect("stride") as usize;
        let bytes = unsafe { std::slice::from_raw_parts_mut(map.ptr() as *mut u8, map.length()) };
        for y in 0..h {
            for x in 0..w {
                let at = y * stride + x * 4;
                bytes[at..at + 4].copy_from_slice(&color);
            }
        }
        drop(map);
        let _ = buf.sync_plane(0, DmabufSyncFlags::END | DmabufSyncFlags::WRITE);
    }

    /// The whole trait surface, driven the way Smithay drives it.
    #[test]
    fn a_frame_through_the_trait_api_clears_and_draws() {
        let Some(mut h) = harness() else { return };
        let mut target = buffer(&mut h.allocator, 64, 64);

        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let mut frame = h
            .renderer
            .render(&mut framebuffer, (64, 64).into(), Transform::Normal)
            .expect("render");

        frame
            .clear(
                Color32F::from([0.0, 0.0, 0.0, 1.0]),
                &all(frame.output_size().w, frame.output_size().h),
            )
            .expect("clear");
        frame
            .draw_solid(
                Rectangle::new(Point::from((0, 0)), Size::from((32, 32))),
                &all(32, 32),
                Color32F::from([0.0, 1.0, 0.0, 1.0]),
            )
            .expect("draw_solid");
        let _ = frame.finish().expect("finish");
        drop(framebuffer);

        // Green is byte 1. Checked either side of the edge, so an off-by-one
        // or a vertical flip fails rather than looking plausible.
        assert_eq!(pixel(&target, 0, 0), [0, 255, 0, 255], "inside");
        assert_eq!(pixel(&target, 31, 31), [0, 255, 0, 255], "inside, corner");
        assert_eq!(pixel(&target, 32, 0), [0, 0, 0, 255], "right of it");
        assert_eq!(pixel(&target, 0, 32), [0, 0, 0, 255], "below it");
    }

    #[test]
    fn an_imported_dmabuf_can_be_rendered() {
        let Some(mut h) = harness() else { return };

        let source = buffer(&mut h.allocator, 32, 32);
        // B, G, R, A: pure blue.
        fill(&source, [255, 0, 0, 255], 32, 32);
        let texture = h.renderer.import_dmabuf(&source, None).expect("import");
        assert_eq!(texture.width(), 32);
        assert_eq!(texture.format(), Some(Fourcc::Argb8888));

        let mut target = buffer(&mut h.allocator, 64, 64);
        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let mut frame = h
            .renderer
            .render(&mut framebuffer, (64, 64).into(), Transform::Normal)
            .expect("render");

        frame
            .clear(
                Color32F::from([0.0, 0.0, 0.0, 1.0]),
                &all(frame.output_size().w, frame.output_size().h),
            )
            .expect("clear");
        frame
            .render_texture_from_to(
                &texture,
                Rectangle::from_size(Size::from((32.0, 32.0))),
                Rectangle::new(Point::from((16, 16)), Size::from((32, 32))),
                &all(32, 32),
                &[],
                Transform::Normal,
                1.0,
            )
            .expect("render_texture_from_to");
        let _ = frame.finish().expect("finish");
        drop(framebuffer);

        assert_eq!(
            pixel(&target, 32, 32),
            [255, 0, 0, 255],
            "middle of texture"
        );
        assert_eq!(pixel(&target, 8, 8), [0, 0, 0, 255], "outside it");
    }

    /// The difference between the two cache calls, which is the whole reason
    /// `invalidate_caches` exists: a reap keeps an entry whose buffer is still
    /// alive, and after a device loss that entry is the stale one.
    #[test]
    fn invalidating_the_caches_drops_what_a_reap_would_keep() {
        let Some(mut h) = harness() else { return };

        let source = buffer(&mut h.allocator, 32, 32);
        let mut target = buffer(&mut h.allocator, 32, 32);
        h.renderer.import_dmabuf(&source, None).expect("import");
        drop(h.renderer.bind(&mut target).expect("bind"));
        assert_eq!(h.renderer.imported.len(), 1, "the import was cached");
        assert_eq!(h.renderer.targets.len(), 1, "the target was cached");

        // Both buffers are still held here, so there is nothing dead to take.
        h.renderer.cleanup_texture_cache().expect("cleanup");
        assert_eq!(
            h.renderer.imported.len(),
            1,
            "a live import survives a reap"
        );
        assert_eq!(h.renderer.targets.len(), 1, "a live target survives a reap");

        h.renderer.invalidate_caches().expect("invalidate");
        assert!(h.renderer.imported.is_empty(), "the import went anyway");
        assert!(h.renderer.targets.is_empty(), "the target went anyway");

        // Dropped, not lost: the buffer is still there to import again, which
        // is what makes this safe to call on a surface a client is still
        // showing.
        h.renderer.import_dmabuf(&source, None).expect("re-import");
        assert_eq!(h.renderer.imported.len(), 1, "re-imported from the dmabuf");
    }

    /// The second monitor's geometry: one buffer spanning every output, drawn
    /// at minus the output's position so each shows its own part.
    ///
    /// An output at x=2560 draws a 5120-wide shell at dst.x = -2560, and the
    /// only difference from the output at x=0 is that sign. If a negative
    /// destination is mishandled the first monitor is perfect and the second
    /// shows the clear colour, which reads as a dead output rather than as a
    /// rendering bug.
    #[test]
    fn a_texture_at_a_negative_offset_shows_its_far_side() {
        let Some(mut h) = harness() else { return };

        // Two halves, so which part landed on screen is visible in the pixel
        // and not just whether anything did.
        let source = buffer(&mut h.allocator, 64, 32);
        fill(&source, [255, 0, 0, 255], 64, 32);
        {
            source
                .sync_plane(0, DmabufSyncFlags::START | DmabufSyncFlags::WRITE)
                .expect("sync");
            let map = source.map_plane(0, DmabufMappingMode::WRITE).expect("map");
            let stride = source.strides().next().expect("stride") as usize;
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(map.ptr() as *mut u8, map.length()) };
            for y in 0..32 {
                for x in 32..64 {
                    // Green: the right half.
                    bytes[y * stride + x * 4..y * stride + x * 4 + 4]
                        .copy_from_slice(&[0, 255, 0, 255]);
                }
            }
            drop(map);
            let _ = source.sync_plane(0, DmabufSyncFlags::END | DmabufSyncFlags::WRITE);
        }
        let texture = h.renderer.import_dmabuf(&source, None).expect("import");

        // A 32-wide "output" showing the second half of a 64-wide buffer.
        let mut target = buffer(&mut h.allocator, 32, 32);
        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let mut frame = h
            .renderer
            .render(&mut framebuffer, (32, 32).into(), Transform::Normal)
            .expect("render");
        frame
            .clear(
                Color32F::from([0.0, 0.0, 1.0, 1.0]),
                &all(frame.output_size().w, frame.output_size().h),
            )
            .expect("clear");
        frame
            .render_texture_from_to(
                &texture,
                Rectangle::from_size(Size::from((64.0, 32.0))),
                Rectangle::new(Point::from((-32, 0)), Size::from((64, 32))),
                &all(64, 32),
                &[],
                Transform::Normal,
                1.0,
            )
            .expect("render_texture_from_to");
        let _ = frame.finish().expect("finish");
        drop(framebuffer);

        // Green everywhere: this output shows the buffer's right half only.
        for x in [1usize, 16, 30] {
            assert_eq!(
                pixel(&target, x, 16),
                [0, 255, 0, 255],
                "x={x} should be the texture's right half, not the clear colour"
            );
        }
    }

    #[test]
    fn off_screen_negative_damage_does_not_shift_onto_the_framebuffer() {
        let Some(mut h) = harness() else { return };

        let source = buffer(&mut h.allocator, 64, 32);
        fill(&source, [0, 255, 0, 255], 64, 32);
        let texture = h.renderer.import_dmabuf(&source, None).expect("import");

        let mut target = buffer(&mut h.allocator, 32, 32);
        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let mut frame = h
            .renderer
            .render(&mut framebuffer, (32, 32).into(), Transform::Normal)
            .expect("render");
        frame
            .clear(
                Color32F::from([0.0, 0.0, 1.0, 1.0]),
                &all(frame.output_size().w, frame.output_size().h),
            )
            .expect("clear");
        // Element starts at x = -32, so damage (0..16) relative to dst sits at
        // x = -32..-16 (entirely off-screen) and damage (0..40) sits at
        // x = -32..8 (only 0..8 on-screen).
        frame
            .render_texture_from_to(
                &texture,
                Rectangle::from_size(Size::from((64.0, 32.0))),
                Rectangle::new(Point::from((-32, 0)), Size::from((64, 32))),
                &[Rectangle::new(Point::from((0, 0)), Size::from((16, 32)))],
                &[],
                Transform::Normal,
                1.0,
            )
            .expect("off-screen damage draw");
        frame
            .render_texture_from_to(
                &texture,
                Rectangle::from_size(Size::from((64.0, 32.0))),
                Rectangle::new(Point::from((-32, 0)), Size::from((64, 32))),
                &[Rectangle::new(Point::from((0, 0)), Size::from((40, 32)))],
                &[],
                Transform::Normal,
                1.0,
            )
            .expect("partially on-screen damage draw");
        let _ = frame.finish().expect("finish");
        drop(framebuffer);

        // x in [0, 8) was damaged; x >= 8 must keep the blue clear colour (B is byte 0).
        assert_eq!(pixel(&target, 4, 16), [0, 255, 0, 255], "damaged prefix");
        assert_eq!(
            pixel(&target, 12, 16),
            [255, 0, 0, 255],
            "undamaged region beyond x=8 must not be overwritten"
        );
    }

    /// The same geometry again, but through the damage tracker the compositor
    /// actually renders with rather than a bare frame.
    ///
    /// render_frame takes elements positioned relative to the output, so the
    /// shell — one buffer spanning every monitor — is handed to the second
    /// output at a negative x. The bare-frame test above proves the renderer
    /// draws that; this proves the tracker does not discard it on the way,
    /// which is the other way the second monitor ends up showing nothing but
    /// the clear colour.
    #[test]
    fn the_damage_tracker_keeps_an_element_that_starts_off_screen() {
        use smithay::backend::renderer::damage::OutputDamageTracker;
        use smithay::backend::renderer::element::texture::TextureRenderElement;
        use smithay::backend::renderer::element::{Id, Kind};
        use smithay::output::{Mode as OutputMode, Output, PhysicalProperties, Subpixel};

        let Some(mut h) = harness() else { return };

        let source = buffer(&mut h.allocator, 64, 32);
        fill(&source, [0, 255, 0, 255], 64, 32);
        let texture = h.renderer.import_dmabuf(&source, None).expect("import");

        let output = Output::new(
            "DP-3".to_owned(),
            PhysicalProperties {
                size: (600, 340).into(),
                subpixel: Subpixel::Unknown,
                make: "test".to_owned(),
                model: "test".to_owned(),
                serial_number: "test".to_owned(),
            },
        );
        let mode = OutputMode {
            size: (32, 32).into(),
            refresh: 60_000,
        };
        output.change_current_state(Some(mode), None, None, Some((32, 0).into()));
        output.set_preferred(mode);
        let mut tracker = OutputDamageTracker::from_output(&output);

        let element = TextureRenderElement::from_static_texture(
            Id::new(),
            h.renderer.context_id(),
            // Minus the output's position in the layout, as udev.rs does.
            (-32.0, 0.0),
            texture.clone(),
            1,
            Transform::Normal,
            None,
            None,
            None,
            None,
            Kind::Unspecified,
        );

        let mut target = buffer(&mut h.allocator, 32, 32);
        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        tracker
            .render_output(
                &mut h.renderer,
                &mut framebuffer,
                0,
                &[element],
                Color32F::from([0.0, 0.0, 1.0, 1.0]),
            )
            .expect("render_output");
        drop(framebuffer);

        for x in [1usize, 16, 30] {
            assert_eq!(
                pixel(&target, x, 16),
                [0, 255, 0, 255],
                "x={x} should be the shell, not the clear colour"
            );
        }
    }

    /// A shell element with a stable id has to carry damage, or the second
    /// frame is never drawn.
    ///
    /// The id has to be stable: a fresh one per frame makes the tracker treat
    /// the shell as a new element every time and repaint the whole output for
    /// ever. But a stable id means the tracker decides whether to redraw by
    /// asking the element what changed, and one built with
    /// DamageSnapshot::empty() answers "nothing" for ever — the outputs go
    /// quiet after the first frame while WebKit carries on painting.
    #[test]
    fn a_stable_element_id_still_redraws_when_its_damage_changes() {
        use smithay::backend::renderer::damage::OutputDamageTracker;
        use smithay::backend::renderer::element::texture::TextureRenderElement;
        use smithay::backend::renderer::element::{Id, Kind};
        use smithay::backend::renderer::utils::DamageBag;
        use smithay::output::{Mode as OutputMode, Output, PhysicalProperties, Subpixel};

        let Some(mut h) = harness() else { return };

        let source = buffer(&mut h.allocator, 32, 32);
        fill(&source, [0, 255, 0, 255], 32, 32);
        let texture = h.renderer.import_dmabuf(&source, None).expect("import");

        let output = Output::new(
            "DP-1".to_owned(),
            PhysicalProperties {
                size: (600, 340).into(),
                subpixel: Subpixel::Unknown,
                make: "test".to_owned(),
                model: "test".to_owned(),
                serial_number: "test".to_owned(),
            },
        );
        let mode = OutputMode {
            size: (32, 32).into(),
            refresh: 60_000,
        };
        output.change_current_state(Some(mode), None, None, Some((0, 0).into()));
        output.set_preferred(mode);

        let id = Id::new();
        let mut bag: DamageBag<i32, BufferCoord> = DamageBag::default();
        let mut target = buffer(&mut h.allocator, 32, 32);

        let element = |bag: &DamageBag<i32, BufferCoord>, renderer: &VulkanRenderer| {
            TextureRenderElement::from_texture_with_damage(
                id.clone(),
                renderer.context_id(),
                (0.0, 0.0),
                texture.clone(),
                1,
                Transform::Normal,
                None,
                None,
                None,
                None,
                bag.snapshot(),
                Kind::Unspecified,
            )
        };

        let mut tracker = OutputDamageTracker::from_output(&output);
        // The buffer age matters: 0 means "the contents of this buffer are
        // unknown", which always reports full damage and would make every
        // assertion below pass regardless.
        let render = |h: &mut Harness,
                      tracker: &mut OutputDamageTracker,
                      target: &mut Dmabuf,
                      bag: &DamageBag<i32, BufferCoord>,
                      age: usize| {
            let el = element(bag, &h.renderer);
            let mut framebuffer = h.renderer.bind(target).expect("bind");
            let result = tracker
                .render_output(
                    &mut h.renderer,
                    &mut framebuffer,
                    age,
                    &[el],
                    Color32F::from([0.0, 0.0, 1.0, 1.0]),
                )
                .expect("render_output");
            let damaged = result.damage.map(|d| !d.is_empty()).unwrap_or(false);
            drop(framebuffer);
            damaged
        };

        bag.add([Rectangle::from_size(Size::from((32, 32)))]);
        assert!(
            render(&mut h, &mut tracker, &mut target, &bag, 0),
            "the first frame always draws"
        );

        // Nothing new: the shell has not painted, so there is nothing to do.
        assert!(
            !render(&mut h, &mut tracker, &mut target, &bag, 1),
            "an unchanged shell should not repaint"
        );

        // A new frame from WebKit. Without the damage this returns false and
        // the output stops for good.
        bag.add([Rectangle::from_size(Size::from((32, 32)))]);
        assert!(
            render(&mut h, &mut tracker, &mut target, &bag, 1),
            "a new shell frame has to redraw, or the display freezes"
        );
    }

    /// A small element in front must not stop a large one behind it from
    /// being drawn everywhere else.
    ///
    /// This is the shape of the compositor's own list: the shell is one buffer
    /// spanning every output and every window sits in front of part of it. If
    /// the element in front suppresses the one behind beyond its own
    /// rectangle, the desktop is replaced by the clear colour the moment a
    /// window opens.
    #[test]
    fn an_element_in_front_only_covers_its_own_rectangle() {
        use smithay::backend::renderer::damage::OutputDamageTracker;
        use smithay::backend::renderer::element::texture::TextureRenderElement;
        use smithay::backend::renderer::element::{Id, Kind};
        use smithay::backend::renderer::utils::DamageBag;
        use smithay::output::{Mode as OutputMode, Output, PhysicalProperties, Subpixel};

        let Some(mut h) = harness() else { return };

        // The "shell": wider than the output, as the real one is.
        let shell_buf = buffer(&mut h.allocator, 128, 64);
        fill(&shell_buf, [0, 255, 0, 255], 128, 64);
        let shell = h.renderer.import_dmabuf(&shell_buf, None).expect("shell");

        // The "window": small, opaque, in front.
        let win_buf = buffer(&mut h.allocator, 16, 16);
        fill(&win_buf, [0, 0, 255, 255], 16, 16);
        let window = h.renderer.import_dmabuf(&win_buf, None).expect("window");

        let output = Output::new(
            "DP-1".to_owned(),
            PhysicalProperties {
                size: (600, 340).into(),
                subpixel: Subpixel::Unknown,
                make: "test".to_owned(),
                model: "test".to_owned(),
                serial_number: "test".to_owned(),
            },
        );
        let mode = OutputMode {
            size: (64, 64).into(),
            refresh: 60_000,
        };
        output.change_current_state(Some(mode), None, None, Some((0, 0).into()));
        output.set_preferred(mode);
        let mut tracker = OutputDamageTracker::from_output(&output);

        let mut bag: DamageBag<i32, BufferCoord> = DamageBag::default();
        bag.add([Rectangle::from_size(Size::from((128, 64)))]);

        let shell_element = TextureRenderElement::from_texture_with_damage(
            Id::new(),
            h.renderer.context_id(),
            (0.0, 0.0),
            shell.clone(),
            1,
            Transform::Normal,
            None,
            None,
            None,
            None,
            bag.snapshot(),
            Kind::Unspecified,
        );
        let window_element = TextureRenderElement::from_static_texture(
            Id::new(),
            h.renderer.context_id(),
            (0.0, 0.0),
            window.clone(),
            1,
            Transform::Normal,
            None,
            None,
            None,
            None,
            Kind::Unspecified,
        );

        let mut target = buffer(&mut h.allocator, 64, 64);
        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        tracker
            .render_output(
                &mut h.renderer,
                &mut framebuffer,
                0,
                // Front to back, as the compositor builds it.
                &[window_element, shell_element],
                Color32F::from([1.0, 0.0, 0.0, 1.0]),
            )
            .expect("render_output");
        drop(framebuffer);

        // Under the window: the window.
        assert_eq!(pixel(&target, 8, 8), [0, 0, 255, 255], "the window itself");
        // Everywhere else: the shell, not the clear colour.
        for (x, y) in [(40usize, 8usize), (8, 40), (40, 40), (60, 60)] {
            assert_eq!(
                pixel(&target, x, y),
                [0, 255, 0, 255],
                "({x},{y}) should be the shell, not the clear colour"
            );
        }
    }

    /// An X-format buffer is opaque, whatever is in the byte where alpha
    /// would be.
    ///
    /// Vulkan has no X formats, so XRGB8888 is imported as B8G8R8A8_UNORM and
    /// the fourth byte is sampled as alpha. Clients leave it zero — it is
    /// defined as ignored — so taking it at face value makes an opaque window
    /// vanish, leaving only whatever bytes happened to be non-zero. That is a
    /// terminal showing its glyphs over nothing at all.
    #[test]
    fn an_x_format_buffer_is_opaque_whatever_its_fourth_byte_says() {
        let Some(mut h) = harness() else { return };

        let source = h
            .allocator
            .create_buffer(32, 32, Fourcc::Xrgb8888, &[Modifier::Linear])
            .expect("gbm allocation")
            .export()
            .expect("export");
        // Blue, with the ignored byte left at zero as a client leaves it.
        fill(&source, [255, 0, 0, 0], 32, 32);

        let texture = h.renderer.import_dmabuf(&source, None).expect("import");
        assert_eq!(texture.format(), Some(Fourcc::Xrgb8888));

        let mut target = buffer(&mut h.allocator, 32, 32);
        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let mut frame = h
            .renderer
            .render(&mut framebuffer, (32, 32).into(), Transform::Normal)
            .expect("render");
        // Red underneath, so a transparent draw is obvious rather than black.
        frame
            .clear(
                Color32F::from([1.0, 0.0, 0.0, 1.0]),
                &all(frame.output_size().w, frame.output_size().h),
            )
            .expect("clear");
        frame
            .render_texture_from_to(
                &texture,
                Rectangle::from_size(Size::from((32.0, 32.0))),
                Rectangle::new(Point::from((0, 0)), Size::from((32, 32))),
                &all(32, 32),
                &[],
                Transform::Normal,
                1.0,
            )
            .expect("render_texture_from_to");
        let _ = frame.finish().expect("finish");
        drop(framebuffer);

        assert_eq!(
            pixel(&target, 16, 16),
            [255, 0, 0, 255],
            "the buffer is opaque blue, not the red behind it"
        );
    }

    /// Damage arrives as several rectangles, and every one of them has to be
    /// drawn.
    ///
    /// The pipeline declares a single scissor, so handing cmd_set_scissor an
    /// array sets registers nothing reads: everything after the first
    /// rectangle is silently dropped. That is not a corner case — the moment a
    /// window sits in front of the shell, the region of the shell still
    /// visible is a frame around it, which is four rectangles. Only the first
    /// was drawn, so the desktop survived above the window and the strips
    /// beside and below it were left at the clear colour.
    #[test]
    fn every_damage_rectangle_is_drawn_not_just_the_first() {
        let Some(mut h) = harness() else { return };

        let source = buffer(&mut h.allocator, 64, 64);
        fill(&source, [0, 255, 0, 255], 64, 64);
        let texture = h.renderer.import_dmabuf(&source, None).expect("import");

        let mut target = buffer(&mut h.allocator, 64, 64);
        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let mut frame = h
            .renderer
            .render(&mut framebuffer, (64, 64).into(), Transform::Normal)
            .expect("render");
        frame
            .clear(
                Color32F::from([0.0, 0.0, 1.0, 1.0]),
                &all(frame.output_size().w, frame.output_size().h),
            )
            .expect("clear");

        // A frame around a hole, as the visible part of the shell is when a
        // window covers its middle.
        let damage = [
            Rectangle::new(Point::from((0, 0)), Size::from((64, 8))),
            Rectangle::new(Point::from((0, 56)), Size::from((64, 8))),
            Rectangle::new(Point::from((0, 8)), Size::from((8, 48))),
            Rectangle::new(Point::from((56, 8)), Size::from((8, 48))),
        ];
        frame
            .render_texture_from_to(
                &texture,
                Rectangle::from_size(Size::from((64.0, 64.0))),
                Rectangle::new(Point::from((0, 0)), Size::from((64, 64))),
                &damage,
                &[],
                Transform::Normal,
                1.0,
            )
            .expect("render_texture_from_to");
        let _ = frame.finish().expect("finish");
        drop(framebuffer);

        // Every side of the frame.
        for (x, y, side) in [
            (32usize, 4usize, "top"),
            (32, 60, "bottom"),
            (4, 32, "left"),
            (60, 32, "right"),
        ] {
            assert_eq!(
                pixel(&target, x, y),
                [0, 255, 0, 255],
                "the {side} damage rectangle was not drawn"
            );
        }
        // The hole is not damaged, so it keeps the clear colour.
        assert_eq!(pixel(&target, 32, 32), [255, 0, 0, 255], "undamaged middle");
    }

    /// No damage means nothing to draw, and for the clear that is the whole
    /// difference between a desktop and a blank screen.
    ///
    /// Smithay clears only what it has worked out needs clearing, and with a
    /// nearly fullscreen opaque window in front of everything that is
    /// frequently nothing at all. Reading an empty list as "the whole output"
    /// erases the frame that was already there, and only what happened to be
    /// damaged that frame is drawn back — a terminal's text, and nothing else.
    #[test]
    fn a_clear_with_no_damage_leaves_the_frame_alone() {
        let Some(mut h) = harness() else { return };
        let mut target = buffer(&mut h.allocator, 32, 32);

        // A frame worth keeping.
        {
            let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
            let mut frame = h
                .renderer
                .render(&mut framebuffer, (32, 32).into(), Transform::Normal)
                .expect("render");
            frame
                .clear(Color32F::from([0.0, 1.0, 0.0, 1.0]), &all(32, 32))
                .expect("clear");
            let _ = frame.finish().expect("finish");
        }
        assert_eq!(pixel(&target, 16, 16), [0, 255, 0, 255], "the frame before");

        // A frame with nothing to clear must not touch it.
        {
            let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
            let mut frame = h
                .renderer
                .render(&mut framebuffer, (32, 32).into(), Transform::Normal)
                .expect("render");
            frame
                .clear(Color32F::from([1.0, 0.0, 0.0, 1.0]), &[])
                .expect("clear");
            let _ = frame.finish().expect("finish");
        }
        assert_eq!(
            pixel(&target, 16, 16),
            [0, 255, 0, 255],
            "an empty clear wiped the frame"
        );
    }

    #[test]
    fn clearing_to_transparent_replaces_existing_pixels() {
        let Some(mut h) = harness() else { return };
        let mut target = buffer(&mut h.allocator, 32, 32);

        {
            let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
            let mut frame = h
                .renderer
                .render(&mut framebuffer, (32, 32).into(), Transform::Normal)
                .expect("render");
            frame
                .clear(Color32F::from([0.0, 1.0, 0.0, 1.0]), &all(32, 32))
                .expect("opaque clear");
            let _ = frame.finish().expect("finish");
        }
        assert_eq!(pixel(&target, 16, 16), [0, 255, 0, 255]);

        {
            let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
            let mut frame = h
                .renderer
                .render(&mut framebuffer, (32, 32).into(), Transform::Normal)
                .expect("render");
            frame
                .clear(Color32F::from([0.0, 0.0, 0.0, 0.0]), &all(32, 32))
                .expect("transparent clear");
            let _ = frame.finish().expect("finish");
        }
        assert_eq!(
            pixel(&target, 16, 16),
            [0, 0, 0, 0],
            "clearing to transparent must replace pixels rather than blend"
        );
    }

    #[test]
    fn dropping_an_unfinished_frame_releases_its_target_back_to_foreign() {
        let Some(mut h) = harness() else { return };
        let mut target = buffer(&mut h.allocator, 32, 32);

        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let image = framebuffer.image().clone();
        {
            let _frame = h
                .renderer
                .render(&mut framebuffer, (32, 32).into(), Transform::Normal)
                .expect("render");
            // Drop without calling finish().
        }
        // The drop path must have released the image back to FOREIGN_EXT.
        let next = image.acquire_barrier(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!(next.src_queue_family_index, vk::QUEUE_FAMILY_FOREIGN_EXT);
    }

    #[test]
    fn importing_the_same_buffer_twice_reuses_the_image() {
        // Without this the renderer would allocate a fresh VkImage and a fresh
        // memory import for every surface, every frame.
        let Some(mut h) = harness() else { return };
        let source = buffer(&mut h.allocator, 16, 16);

        let first = h.renderer.import_dmabuf(&source, None).expect("first");
        let second = h.renderer.import_dmabuf(&source, None).expect("second");

        assert!(
            std::sync::Arc::ptr_eq(&first.image, &second.image),
            "the second import allocated a second image"
        );
    }

    /// A rotated display, drawn the way Smithay asks for it.
    ///
    /// `render` is given the *framebuffer* size and the transform, and the
    /// rectangles that follow are in the transformed space — the same way round
    /// as GLES, which sets its viewport to the size it was handed and only then
    /// swaps the axes for its projection.
    ///
    /// So a 32x16 framebuffer rotated 90 degrees holds a 16x32 desktop, and
    /// `transform_point_in` maps `(x, y)` in that desktop to `(32 - y, x)`.
    /// The top quarter of the desktop — y 0..8, full width — becomes the right
    /// strip of the framebuffer: x 24..32, y 0..16. An unrotated draw of the
    /// same rectangle would instead fill x 0..16, y 0..8, which is what the two
    /// "distinguishes" assertions below pin down.
    #[test]
    fn a_rotated_output_puts_pixels_where_the_rotation_says() {
        let Some(mut h) = harness() else { return };
        let mut target = buffer(&mut h.allocator, 32, 16);

        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let mut frame = h
            .renderer
            .render(&mut framebuffer, (32, 16).into(), Transform::_90)
            .expect("a rotated output must be supported");
        assert_eq!(frame.transformation(), Transform::_90);
        assert_eq!(
            frame.output_size(),
            Size::from((16, 32)),
            "a rotated frame reports the desktop it holds"
        );

        frame
            .clear(
                Color32F::from([0.0, 0.0, 0.0, 1.0]),
                &all(frame.output_size().w, frame.output_size().h),
            )
            .expect("clear");
        frame
            .draw_solid(
                Rectangle::new(Point::from((0, 0)), Size::from((16, 8))),
                &all(16, 8),
                Color32F::from([0.0, 1.0, 0.0, 1.0]),
            )
            .expect("draw");
        let _ = frame.finish().expect("finish");
        drop(framebuffer);

        // Green is byte 1.
        assert_eq!(
            pixel(&target, 29, 2),
            [0, 255, 0, 255],
            "inside the rotated strip"
        );
        assert_eq!(pixel(&target, 4, 2), [0, 0, 0, 255], "left of it");

        // The two pixels where a rotated and an unrotated draw disagree.
        assert_eq!(
            pixel(&target, 28, 12),
            [0, 255, 0, 255],
            "an unrotated draw would have missed this"
        );
        assert_eq!(
            pixel(&target, 4, 4),
            [0, 0, 0, 255],
            "an unrotated draw would have covered this"
        );
    }

    /// The clear covers the whole framebuffer whatever the rotation.
    #[test]
    fn every_output_transform_clears_the_whole_target() {
        let Some(mut h) = harness() else { return };
        for transform in [
            Transform::Normal,
            Transform::_90,
            Transform::_180,
            Transform::_270,
            Transform::Flipped,
            Transform::Flipped90,
            Transform::Flipped180,
            Transform::Flipped270,
        ] {
            // Square, so one buffer works for every transform.
            let mut target = buffer(&mut h.allocator, 32, 32);
            let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
            let mut frame = h
                .renderer
                .render(&mut framebuffer, (32, 32).into(), transform)
                .unwrap_or_else(|e| panic!("{transform:?}: {e}"));
            frame
                .clear(
                    Color32F::from([1.0, 0.0, 0.0, 1.0]),
                    &all(frame.output_size().w, frame.output_size().h),
                )
                .expect("clear");
            let _ = frame.finish().expect("finish");
            drop(framebuffer);

            for (x, y) in [(0, 0), (31, 0), (0, 31), (31, 31), (16, 16)] {
                assert_eq!(
                    pixel(&target, x, y),
                    [0, 0, 255, 255],
                    "{transform:?} left {x},{y} unclear"
                );
            }
        }
    }

    /// What a screenshot does: render, then read the framebuffer back.
    #[test]
    fn a_framebuffer_can_be_copied_back_into_memory() {
        use smithay::backend::renderer::TextureMapping as _;

        let Some(mut h) = harness() else { return };
        let mut target = buffer(&mut h.allocator, 32, 32);

        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let mut frame = h
            .renderer
            .render(&mut framebuffer, (32, 32).into(), Transform::Normal)
            .expect("render");
        frame
            .clear(
                Color32F::from([0.0, 0.0, 0.0, 1.0]),
                &all(frame.output_size().w, frame.output_size().h),
            )
            .expect("clear");
        frame
            .draw_solid(
                Rectangle::new(Point::from((0, 0)), Size::from((16, 32))),
                &all(16, 32),
                Color32F::from([1.0, 0.0, 0.0, 1.0]),
            )
            .expect("draw");
        let _ = frame.finish().expect("finish");

        let mapping = h
            .renderer
            .copy_framebuffer(
                &framebuffer,
                Rectangle::new(Point::from((0, 0)), Size::from((32, 32))),
                Fourcc::Argb8888,
            )
            .expect("copy_framebuffer");
        assert_eq!(mapping.width(), 32);
        assert_eq!(mapping.height(), 32);
        assert!(!mapping.flipped());

        let pixels = h.renderer.map_texture(&mapping).expect("map_texture");
        // Tightly packed, so the stride is the width.
        assert_eq!(pixels.len(), 32 * 32 * 4);
        let at = |x: usize, y: usize| {
            let i = (y * 32 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        // Red is byte 2 in ARGB8888.
        assert_eq!(at(4, 4), [0, 0, 255, 255], "the drawn half");
        assert_eq!(at(24, 4), [0, 0, 0, 255], "the cleared half");
        drop(framebuffer);

        // Not destructive: the framebuffer still holds what was drawn.
        assert_eq!(pixel(&target, 4, 4), [0, 0, 255, 255]);
    }

    /// The background blur: capture the framebuffer, downsample it, then smear
    /// a hard edge back over the target.
    #[test]
    fn a_background_blur_smears_a_hard_edge() {
        let Some(mut h) = harness() else { return };
        let mut target = buffer(&mut h.allocator, 64, 64);
        let mut capture = buffer(&mut h.allocator, 16, 16);

        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let mut frame = h
            .renderer
            .render(&mut framebuffer, (64, 64).into(), Transform::Normal)
            .expect("render");
        frame
            .clear(Color32F::from([0.0, 0.0, 0.0, 1.0]), &all(64, 64))
            .expect("clear");
        // A white square in the middle, on black. Large enough that the blur's
        // nine taps all land on it in the centre, so the test can tell "still
        // white" from "smeared at the edge".
        frame
            .draw_solid(
                Rectangle::new(Point::from((16, 16)), Size::from((32, 32))),
                &all(32, 32),
                Color32F::from([1.0, 1.0, 1.0, 1.0]),
            )
            .expect("square");

        let image = frame
            .capture_to(
                &mut capture,
                Rectangle::from_size((64, 64).into()),
                Rectangle::from_size((16, 16).into()),
                TextureFilter::Linear,
            )
            .expect("capture");
        assert!(
            image.is_sampleable(),
            "a blur capture target must carry SAMPLED image usage"
        );
        frame
            .draw_background_blur(
                &image,
                Rectangle::from_size((16.0, 16.0).into()),
                Rectangle::from_size((64, 64).into()),
                &all(64, 64),
                1.0,
            )
            .expect("blur");
        let _ = frame.finish().expect("finish");
        drop(framebuffer);

        // The blur spreads the square outward: the middle is brightest, a
        // pixel just outside its edge picked some up, and a far corner stayed
        // black. The exact weights are the shader's business; the gradient is
        // what says a blur ran at all.
        let centre = pixel(&target, 32, 32);
        let edge = pixel(&target, 14, 32);
        let far = pixel(&target, 2, 2);
        assert!(
            centre[0] > edge[0],
            "centre {centre:?} should be brighter than edge {edge:?}"
        );
        assert!(
            edge[0] > far[0],
            "edge {edge:?} should pick up the square over far {far:?}"
        );
        assert!(far[0] < 30, "far corner should stay dark: {far:?}");
    }

    #[test]
    fn a_sub_region_copies_only_that_region() {
        let Some(mut h) = harness() else { return };
        let mut target = buffer(&mut h.allocator, 32, 32);
        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let mut frame = h
            .renderer
            .render(&mut framebuffer, (32, 32).into(), Transform::Normal)
            .expect("render");
        frame
            .clear(
                Color32F::from([0.0, 0.0, 1.0, 1.0]),
                &all(frame.output_size().w, frame.output_size().h),
            )
            .expect("clear");
        let _ = frame.finish().expect("finish");

        let mapping = h
            .renderer
            .copy_framebuffer(
                &framebuffer,
                Rectangle::new(Point::from((8, 8)), Size::from((4, 4))),
                Fourcc::Argb8888,
            )
            .expect("copy");
        let pixels = h.renderer.map_texture(&mapping).expect("map");
        assert_eq!(pixels.len(), 4 * 4 * 4, "only the region is copied");
        // Blue is byte 0.
        assert_eq!(&pixels[0..4], &[255, 0, 0, 255]);
    }

    #[test]
    fn an_shm_texture_can_be_read_back() {
        let Some(mut h) = harness() else { return };

        // Allocated by this renderer, so it always has transfer support.
        let pixels: Vec<u8> = std::iter::repeat_n([0u8, 255, 0, 255], 8 * 8)
            .flatten()
            .collect();
        let shm = h
            .renderer
            .import_memory(&pixels, Fourcc::Argb8888, (8, 8).into(), false)
            .expect("import_memory");
        assert!(h.renderer.can_read_texture(&shm).expect("can_read"));

        let mapping = h
            .renderer
            .copy_texture(
                &shm,
                Rectangle::new(Point::from((0, 0)), Size::from((8, 8))),
                Fourcc::Argb8888,
            )
            .expect("copy_texture");
        let out = h.renderer.map_texture(&mapping).expect("map");
        assert_eq!(
            &out[0..4],
            &[0, 255, 0, 255],
            "green survived the round trip"
        );
    }

    /// Readability of an imported buffer follows its modifier, not a guess.
    ///
    /// The transfer usages are only requested where the modifier advertises
    /// them, because asking for one it does not support makes vkCreateImage
    /// refuse a buffer that would otherwise have imported fine. So whether a
    /// dmabuf can be read back is a property of the modifier, and the two have
    /// to agree.
    #[test]
    fn dmabuf_readability_matches_what_the_modifier_advertises() {
        let Some(mut h) = harness() else { return };
        let source = buffer(&mut h.allocator, 8, 8);
        let texture = h.renderer.import_dmabuf(&source, None).expect("import");

        let advertised = format::modifiers(h.renderer.device().physical(), Fourcc::Argb8888)
            .into_iter()
            .find(|s| s.modifier == Modifier::Linear)
            .expect("linear ARGB8888 is supported, the harness checked")
            .transfer_src;

        let reported = h.renderer.can_read_texture(&texture).expect("can_read");
        assert_eq!(
            reported, advertised,
            "can_read_texture disagrees with the modifier's TRANSFER_SRC feature"
        );

        let result = h.renderer.copy_texture(
            &texture,
            Rectangle::new(Point::from((0, 0)), Size::from((8, 8))),
            Fourcc::Argb8888,
        );
        assert_eq!(
            result.is_ok(),
            advertised,
            "copy_texture and can_read_texture must agree"
        );
    }

    /// A fence handed to the renderer becomes a wait on the queue, not a
    /// stall on this thread.
    #[test]
    fn waiting_on_a_fence_defers_to_the_gpu() {
        let Some(mut h) = harness() else { return };

        // A real, not-yet-signalled fence: render into a buffer and take the
        // sync point without waiting for it.
        let mut source = buffer(&mut h.allocator, 64, 64);
        let sync = {
            let mut framebuffer = h.renderer.bind(&mut source).expect("bind");
            let mut frame = h
                .renderer
                .render(&mut framebuffer, (64, 64).into(), Transform::Normal)
                .expect("render");
            frame
                .clear(
                    Color32F::from([1.0, 0.0, 0.0, 1.0]),
                    &all(frame.output_size().w, frame.output_size().h),
                )
                .expect("clear");
            frame.finish().expect("finish")
        };
        assert!(sync.contains_fence(), "the frame did not produce a fence");

        // Handing it over must queue a semaphore rather than block.
        assert_eq!(h.renderer.commands.pending_waits(), 0);
        h.renderer.wait(&sync).expect("wait");
        assert_eq!(
            h.renderer.commands.pending_waits(),
            1,
            "the fence was waited on by the CPU instead of the queue"
        );

        // The next submission consumes it and still produces correct pixels.
        let mut target = buffer(&mut h.allocator, 64, 64);
        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let mut frame = h
            .renderer
            .render(&mut framebuffer, (64, 64).into(), Transform::Normal)
            .expect("render");
        frame
            .clear(
                Color32F::from([0.0, 1.0, 0.0, 1.0]),
                &all(frame.output_size().w, frame.output_size().h),
            )
            .expect("clear");
        let after = frame.finish().expect("finish");
        after.wait().expect("wait");
        drop(framebuffer);

        assert_eq!(
            h.renderer.commands.pending_waits(),
            0,
            "the wait was not consumed by the submission"
        );
        assert_eq!(pixel(&target, 32, 32), [0, 255, 0, 255]);
    }

    #[test]
    fn an_already_signalled_sync_point_queues_nothing() {
        let Some(mut h) = harness() else { return };
        h.renderer
            .wait(&SyncPoint::signaled())
            .expect("an already-reached sync point is not an error");
        assert_eq!(h.renderer.commands.pending_waits(), 0);
    }

    /// Draw a texture with a known description and check the result against
    /// what `color.rs` says it should be.
    ///
    /// This is the test that matters for colour: the shader is a translation
    /// of those functions, and nothing else checks that the translation is
    /// faithful. A drifted curve looks like a slightly washed-out image, which
    /// no other assertion here would catch.
    fn convert_and_read(
        h: &mut Harness,
        source: crate::color::Description,
        output: crate::color::Description,
        value: u8,
    ) -> [u8; 4] {
        // A texture holding one known value, opaque.
        let pixels: Vec<u8> = std::iter::repeat_n([value, value, value, 255], 8 * 8)
            .flatten()
            .collect();
        let texture = h
            .renderer
            .import_memory(&pixels, Fourcc::Argb8888, (8, 8).into(), false)
            .expect("import_memory")
            .with_description(source);

        h.renderer.set_output_description(output);

        let mut target = buffer(&mut h.allocator, 16, 16);
        let mut framebuffer = h.renderer.bind(&mut target).expect("bind");
        let mut frame = h
            .renderer
            .render(&mut framebuffer, (16, 16).into(), Transform::Normal)
            .expect("render");
        frame
            .clear(
                Color32F::from([0.0, 0.0, 0.0, 1.0]),
                &all(frame.output_size().w, frame.output_size().h),
            )
            .expect("clear");
        frame
            .render_texture_from_to(
                &texture,
                Rectangle::from_size(Size::from((8.0, 8.0))),
                Rectangle::new(Point::from((0, 0)), Size::from((16, 16))),
                &all(16, 16),
                &[],
                Transform::Normal,
                1.0,
            )
            .expect("draw");
        let _ = frame.finish().expect("finish");
        drop(framebuffer);

        pixel(&target, 8, 8)
    }

    #[test]
    fn the_shader_agrees_with_the_cpu_colour_conversion() {
        use crate::color::{Description, Primaries, TransferFunction};

        let Some(mut h) = harness() else { return };

        let cases = [
            // Linear content onto an sRGB output: the encode alone.
            (
                Description {
                    transfer: TransferFunction::Linear,
                    ..Default::default()
                },
                Description::default(),
            ),
            // sRGB to sRGB: nothing should change.
            (Description::default(), Description::default()),
            // A wide gamut onto a narrow one: the primaries matrix as well.
            (
                Description {
                    transfer: TransferFunction::Srgb,
                    primaries: Primaries::BT2020,
                    ..Default::default()
                },
                Description::default(),
            ),
            // Gamma 2.2 content, which is close to sRGB but not equal to it.
            (
                Description {
                    transfer: TransferFunction::Gamma22,
                    ..Default::default()
                },
                Description::default(),
            ),
        ];

        for (source, output) in cases {
            for value in [64u8, 128, 200] {
                let got = convert_and_read(&mut h, source, output, value);

                let normalised = value as f32 / 255.0;
                let expected = source.convert(&output, [normalised; 3]);
                // ARGB8888 is B, G, R, A in memory, and the input is grey so
                // every channel should agree.
                let want = (expected[0].clamp(0.0, 1.0) * 255.0).round() as i32;

                for (channel, name) in [(got[0], "blue"), (got[1], "green"), (got[2], "red")] {
                    assert!(
                        (channel as i32 - want).abs() <= 3,
                        "{source:?} -> {output:?} at {value}: {name} was {channel}, \\
                         color.rs says {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_texture_in_the_output_space_is_passed_through_unchanged() {
        use crate::color::Description;

        let Some(mut h) = harness() else { return };
        // Identical descriptions: whatever the curve, the value must survive.
        let got = convert_and_read(&mut h, Description::default(), Description::default(), 128);
        for channel in &got[..3] {
            assert!(
                (*channel as i32 - 128).abs() <= 2,
                "an identity conversion changed 128 to {got:?}"
            );
        }
    }

    #[test]
    fn tonemap_on_preserves_hdr_midtones_on_an_sdr_output() {
        use crate::color::{Description, Primaries, TransferFunction};

        let Some(mut h) = harness() else { return };
        let hdr = Description {
            transfer: TransferFunction::Pq,
            primaries: Primaries::BT2020,
            reference_luminance: 203.0,
        };
        let sdr = Description::default();
        // ~100 cd/m² in PQ is encoded near 0.508 (byte 130). In SDR target
        // units (203 nits = 1.0), that is ~0.493 linear -> ~0.732 sRGB (~187/255).
        // Multiplying by tonemap_ratio before the knee crushed it to ~26/255.
        let pq_100nit = (TransferFunction::Pq.from_linear(100.0 / 10_000.0) * 255.0).round() as u8;
        let got = convert_and_read(&mut h, hdr, sdr, pq_100nit);
        let expected_srgb = TransferFunction::Srgb.from_linear(100.0 / 203.0);
        let want = (expected_srgb * 255.0).round() as i32;
        assert!(
            (got[0] as i32 - want).abs() <= 4,
            "100-nit PQ mid-tone on SDR should land near {want}, got {got:?}"
        );
    }

    #[test]
    fn a_texture_defaults_to_sdr_srgb() {
        // What a client that says nothing is assumed to have sent.
        let Some(mut h) = harness() else { return };
        let source = buffer(&mut h.allocator, 8, 8);
        let texture = h.renderer.import_dmabuf(&source, None).expect("import");
        assert_eq!(*texture.description(), crate::color::Description::default());
        assert_eq!(
            *h.renderer.output_description(),
            crate::color::Description::default()
        );
    }

    #[test]
    fn offscreen_needs_an_allocator_and_says_so() {
        use smithay::backend::renderer::Offscreen;

        let Some(mut h) = harness() else { return };
        assert!(!h.renderer.can_allocate());

        let error =
            Offscreen::<Dmabuf>::create_buffer(&mut h.renderer, Fourcc::Argb8888, (16, 16).into())
                .expect_err("a renderer without an allocator cannot create buffers");
        assert!(error.to_string().contains("allocator"), "{error}");
    }

    #[test]
    fn a_renderer_with_an_allocator_creates_its_own_targets() {
        use smithay::backend::allocator::Buffer as _;
        use smithay::backend::renderer::Offscreen;

        let Some(TestGpu { device, node }) = require_gpu() else {
            return;
        };
        let Some(allocator) = gbm_allocator(&node) else {
            return;
        };
        let mut renderer = VulkanRenderer::with_allocator(&device, allocator).expect("renderer");
        assert!(renderer.can_allocate());

        let mut created =
            Offscreen::<Dmabuf>::create_buffer(&mut renderer, Fourcc::Argb8888, (32, 16).into())
                .expect("create_buffer");
        assert_eq!(created.size().w, 32);
        assert_eq!(created.size().h, 16);

        // And it is a real render target: binding and drawing into it works.
        let mut framebuffer = renderer.bind(&mut created).expect("bind");
        let mut frame = renderer
            .render(&mut framebuffer, (32, 16).into(), Transform::Normal)
            .expect("render");
        frame
            .clear(
                Color32F::from([0.0, 1.0, 0.0, 1.0]),
                &all(frame.output_size().w, frame.output_size().h),
            )
            .expect("clear");
        let _ = frame.finish().expect("finish");
    }

    /// The path a screenshot takes: render into an offscreen and read it back
    /// as the same format.
    ///
    /// Asked to read back a format other than the one the target holds, this
    /// renderer refuses — "cannot convert DrmFourcc(AR24) to DrmFourcc(XR24)
    /// while copying" — and every capture on real hardware failed with it,
    /// while the nested GLES renderer converted quietly and hid the mistake.
    #[test]
    fn a_capture_reads_back_the_format_it_rendered() {
        use smithay::backend::renderer::{ExportMem, Offscreen};

        let Some(TestGpu { device, node }) = require_gpu() else {
            return;
        };
        let Some(allocator) = gbm_allocator(&node) else {
            return;
        };
        let mut renderer = VulkanRenderer::with_allocator(&device, allocator).expect("renderer");

        let size: smithay::utils::Size<i32, smithay::utils::Buffer> = (32, 16).into();
        let mut target =
            match Offscreen::<Dmabuf>::create_buffer(&mut renderer, Fourcc::Xrgb8888, size) {
                Ok(target) => target,
                Err(_) => {
                    skip("this gpu cannot allocate an XRGB8888 render target");
                    return;
                }
            };

        let mut framebuffer = renderer.bind(&mut target).expect("bind");
        {
            let mut frame = renderer
                .render(&mut framebuffer, (32, 16).into(), Transform::Normal)
                .expect("render");
            frame
                .clear(Color32F::from([0.0, 0.0, 1.0, 1.0]), &all(32, 16))
                .expect("clear");
            let _ = frame.finish().expect("finish");
        }

        let mapping = renderer
            .copy_framebuffer(&framebuffer, Rectangle::from_size(size), Fourcc::Xrgb8888)
            .expect("reading back the same format it was rendered in");
        let pixels = renderer.map_texture(&mapping).expect("map");
        assert_eq!(pixels.len(), 32 * 16 * 4);
        // Blue, as it was cleared: BGRA in memory, so the first byte.
        assert_eq!(pixels[0], 255, "blue channel");
        assert_eq!(pixels[1], 0);
        assert_eq!(pixels[2], 0);

        // And the mistake itself, so it cannot come back quietly: asking for a
        // different format is refused rather than converted.
        assert!(
            renderer
                .copy_framebuffer(&framebuffer, Rectangle::from_size(size), Fourcc::Argb8888)
                .is_err(),
            "a conversion this renderer cannot do was accepted"
        );
    }

    /// Blitting one framebuffer into another, which is what a screencopy that
    /// hands back a dmabuf does.
    #[test]
    fn a_blit_copies_between_framebuffers() {
        use smithay::backend::renderer::Blit;

        let Some(mut h) = harness() else { return };

        let modifier_supports_transfer =
            format::modifiers(h.renderer.device().physical(), Fourcc::Argb8888)
                .into_iter()
                .find(|s| s.modifier == Modifier::Linear)
                .map(|s| s.transfer_src && s.transfer_dst)
                .unwrap_or(false);
        if !modifier_supports_transfer {
            skip("linear ARGB8888 cannot be both copied from and into");
            return;
        }

        // Fill the source by rendering into it.
        let mut source = buffer(&mut h.allocator, 32, 32);
        {
            let mut framebuffer = h.renderer.bind(&mut source).expect("bind source");
            let mut frame = h
                .renderer
                .render(&mut framebuffer, (32, 32).into(), Transform::Normal)
                .expect("render");
            frame
                .clear(
                    Color32F::from([1.0, 0.0, 0.0, 1.0]),
                    &all(frame.output_size().w, frame.output_size().h),
                )
                .expect("clear");
            let _ = frame.finish().expect("finish");
        }

        let mut target = buffer(&mut h.allocator, 32, 32);
        {
            let mut framebuffer = h.renderer.bind(&mut target).expect("bind target");
            let mut frame = h
                .renderer
                .render(&mut framebuffer, (32, 32).into(), Transform::Normal)
                .expect("render");
            frame
                .clear(
                    Color32F::from([0.0, 0.0, 1.0, 1.0]),
                    &all(frame.output_size().w, frame.output_size().h),
                )
                .expect("clear");
            let _ = frame.finish().expect("finish");
        }

        // Blit the top-left quarter of the source into the bottom-right of the
        // target, scaling on the way — the reason to use a blit rather than a
        // copy.
        let from = h.renderer.bind(&mut source).expect("bind from");
        let mut to = h.renderer.bind(&mut target).expect("bind to");
        let sync = h
            .renderer
            .blit(
                &from,
                &mut to,
                Rectangle::new(Point::from((0, 0)), Size::from((16, 16))),
                Rectangle::new(Point::from((16, 16)), Size::from((16, 16))),
                TextureFilter::Linear,
            )
            .expect("blit");
        sync.wait().expect("wait");
        drop(to);
        drop(from);

        // Red where the blit landed, blue everywhere else.
        assert_eq!(
            pixel(&target, 24, 24),
            [0, 0, 255, 255],
            "the blitted region"
        );
        assert_eq!(pixel(&target, 4, 4), [255, 0, 0, 255], "untouched");
        // Non-destructive: the source still holds red.
        assert_eq!(
            pixel(&source, 4, 4),
            [0, 0, 255, 255],
            "the source survived"
        );
    }

    #[test]
    fn a_format_conversion_is_refused_rather_than_producing_wrong_bytes() {
        let Some(mut h) = harness() else { return };
        let mut target = buffer(&mut h.allocator, 16, 16);
        let framebuffer = h.renderer.bind(&mut target).expect("bind");

        let error = h
            .renderer
            .copy_framebuffer(
                &framebuffer,
                Rectangle::new(Point::from((0, 0)), Size::from((16, 16))),
                // The buffer is Argb8888; this would need a shader pass.
                Fourcc::Abgr8888,
            )
            .expect_err("a conversion this renderer cannot do must be refused");
        assert!(error.to_string().contains("convert"), "{error}");
    }

    #[test]
    fn the_advertised_formats_are_ones_that_can_actually_be_imported() {
        // Advertising a format the renderer would reject produces buffers it
        // has to refuse later, which a client experiences as a black window
        // rather than as a negotiation failure.
        let Some(h) = harness() else { return };
        let formats = h.renderer.dmabuf_formats();
        assert!(formats.iter().count() > 0, "no importable formats at all");
        for format in formats.iter() {
            assert!(
                h.renderer.has_dmabuf_format(*format),
                "advertised {format:?} but would not accept it"
            );
        }
    }

    #[test]
    fn packed_partial_region_shm_upload_preserves_surrounding_pixels() {
        let Some(TestGpu { device, .. }) = require_gpu() else {
            return;
        };
        let mut renderer = VulkanRenderer::new(&device).expect("renderer");

        let (w, h) = (16usize, 12usize);
        let bg = [10u8, 20, 30, 255];
        let mut pixels: Vec<u8> = std::iter::repeat_n(bg, w * h).flatten().collect();
        let texture = renderer
            .import_memory(
                &pixels,
                Fourcc::Argb8888,
                (w as i32, h as i32).into(),
                false,
            )
            .expect("import_memory");

        // Paint a unique per-pixel pattern across the entire CPU buffer, but
        // only mark an interior sub-rectangle (3, 2, 7x5) as dirty. Pixels
        // outside the dirty rect must remain `bg` on the GPU even though the
        // CPU buffer changed outside the rect.
        let dirty = Rectangle::new((3, 2).into(), (7, 5).into());
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                pixels[i] = (x as u8).wrapping_mul(17).wrapping_add(1);
                pixels[i + 1] = (y as u8).wrapping_mul(23).wrapping_add(2);
                pixels[i + 2] = ((x + y) as u8).wrapping_mul(11).wrapping_add(3);
                pixels[i + 3] = 255;
            }
        }
        renderer
            .update_memory(&texture, &pixels, dirty)
            .expect("partial update_memory");

        let mapping = renderer
            .copy_texture(
                &texture,
                Rectangle::from_size((w as i32, h as i32).into()),
                Fourcc::Argb8888,
            )
            .expect("copy_texture");
        let got = renderer.map_texture(&mapping).expect("map_texture");
        assert_eq!(got.len(), w * h * 4);

        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                let actual = [got[i], got[i + 1], got[i + 2], got[i + 3]];
                let inside = (x as i32) >= dirty.loc.x
                    && (x as i32) < dirty.loc.x + dirty.size.w
                    && (y as i32) >= dirty.loc.y
                    && (y as i32) < dirty.loc.y + dirty.size.h;
                let expected = if inside {
                    [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
                } else {
                    bg
                };
                assert_eq!(actual, expected, "pixel ({x},{y}) inside={inside} mismatch");
            }
        }

        // Preserve validation checks: short buffer, negative origin, empty, OOB.
        assert!(renderer
            .update_memory(&texture, &pixels[..pixels.len() - 4], dirty)
            .is_err());
        assert!(renderer
            .update_memory(
                &texture,
                &pixels,
                Rectangle::new((-1, 0).into(), (4, 4).into())
            )
            .is_err());
        assert!(renderer
            .update_memory(
                &texture,
                &pixels,
                Rectangle::new((0, 0).into(), (0, 4).into())
            )
            .is_err());
        assert!(renderer
            .update_memory(
                &texture,
                &pixels,
                Rectangle::new((12, 0).into(), (8, 4).into())
            )
            .is_err());
    }

    #[test]
    fn staging_buffer_is_reused_and_grown_across_upload_sizes() {
        let Some(TestGpu { device, .. }) = require_gpu() else {
            return;
        };
        let mut renderer = VulkanRenderer::new(&device).expect("renderer");
        assert!(renderer.upload_staging_info().is_none());

        // 1. Initial 8x8 upload allocates staging sized for 8*8*4 = 256 bytes.
        let small: Vec<u8> = std::iter::repeat_n([1u8, 2, 3, 255], 8 * 8)
            .flatten()
            .collect();
        let tex_small = renderer
            .import_memory(&small, Fourcc::Argb8888, (8, 8).into(), false)
            .expect("import small");
        let (handle_1, cap_1) = renderer.upload_staging_info().expect("staging allocated");
        assert_eq!(cap_1, (8 * 8 * 4) as vk::DeviceSize);
        assert_eq!(renderer.upload_staging_allocs, 1);

        // 2. Partial update and another same-size upload reuse the exact same buffer.
        renderer
            .update_memory(
                &tex_small,
                &small,
                Rectangle::new((2, 2).into(), (3, 3).into()),
            )
            .expect("partial small");
        assert_eq!(
            renderer.upload_staging_info(),
            Some((handle_1, cap_1)),
            "smaller partial upload must reuse existing staging buffer"
        );
        assert_eq!(renderer.upload_staging_allocs, 1);

        let _tex_small2 = renderer
            .import_memory(&small, Fourcc::Argb8888, (8, 8).into(), false)
            .expect("import small 2");
        assert_eq!(
            renderer.upload_staging_info(),
            Some((handle_1, cap_1)),
            "same-size upload must reuse existing staging buffer"
        );
        assert_eq!(renderer.upload_staging_allocs, 1);

        // 3. Larger 32x32 upload grows capacity and preserves exact pixels.
        let large: Vec<u8> = std::iter::repeat_n([40u8, 80, 120, 255], 32 * 32)
            .flatten()
            .collect();
        let tex_large = renderer
            .import_memory(&large, Fourcc::Argb8888, (32, 32).into(), false)
            .expect("import large");
        let (handle_2, cap_2) = renderer.upload_staging_info().expect("staging grown");
        assert!(cap_2 >= (32 * 32 * 4) as vk::DeviceSize);
        assert!(cap_2 > cap_1);
        assert_eq!(renderer.upload_staging_allocs, 2);

        // 4. Subsequent smaller upload reuses the grown buffer without shrinking.
        renderer
            .update_memory(
                &tex_small,
                &small,
                Rectangle::new((0, 0).into(), (4, 4).into()),
            )
            .expect("update after grow");
        assert_eq!(renderer.upload_staging_info(), Some((handle_2, cap_2)));
        assert_eq!(renderer.upload_staging_allocs, 2);

        // 5. After cache invalidation, a tiny partial update only allocates
        // staging for the dirty rect, not the full texture!
        renderer.invalidate_caches().expect("invalidate_caches");
        assert!(renderer.upload_staging_info().is_none());

        let dirty = Rectangle::new((5, 6).into(), (4, 3).into());
        let mut large_updated = large.clone();
        for y in 6..9 {
            for x in 5..9 {
                let i = (y * 32 + x) * 4;
                large_updated[i..i + 4].copy_from_slice(&[200, 150, 100, 255]);
            }
        }
        renderer
            .update_memory(&tex_large, &large_updated, dirty)
            .expect("partial after invalidate");
        let (_, cap_partial) = renderer
            .upload_staging_info()
            .expect("partial staging allocated");
        assert_eq!(
            cap_partial,
            (4 * 3 * 4) as vk::DeviceSize,
            "partial update must stage only dirty rect bytes, not the full 32x32 image"
        );
        assert_eq!(renderer.upload_staging_allocs, 3);

        let mapping = renderer
            .copy_texture(
                &tex_large,
                Rectangle::from_size((32, 32).into()),
                Fourcc::Argb8888,
            )
            .expect("copy_texture");
        let got = renderer.map_texture(&mapping).expect("map_texture");
        let at = |x: usize, y: usize| {
            let i = (y * 32 + x) * 4;
            [got[i], got[i + 1], got[i + 2], got[i + 3]]
        };
        assert_eq!(at(6, 7), [200, 150, 100, 255], "inside dirty rect");
        assert_eq!(at(0, 0), [40, 80, 120, 255], "outside dirty rect");
    }

    #[test]
    fn upload_regions_batches_disjoint_and_overlapping_rects() {
        let Some(TestGpu { device, .. }) = require_gpu() else {
            return;
        };
        let mut renderer = VulkanRenderer::new(&device).expect("renderer");

        let (w, h) = (12usize, 10usize);
        let bg = [5u8, 6, 7, 255];
        let base: Vec<u8> = std::iter::repeat_n(bg, w * h).flatten().collect();
        let texture = renderer
            .import_memory(&base, Fourcc::Argb8888, (w as i32, h as i32).into(), false)
            .expect("import");

        // Build a padded-stride buffer with non-zero base offset (8 bytes).
        let base_offset = 8usize;
        let stride = w * 4 + 12;
        let mut strided = vec![0xEEu8; base_offset + stride * h];
        for y in 0..h {
            for x in 0..w {
                let i = base_offset + y * stride + x * 4;
                strided[i..i + 4].copy_from_slice(&[(x * 20) as u8, (y * 25) as u8, 99, 255]);
            }
        }

        // Disjoint regions uploaded in one batched call.
        let r1 = Rectangle::new((1, 1).into(), (3, 2).into());
        let r2 = Rectangle::new((7, 5).into(), (4, 3).into());
        renderer
            .upload_regions(
                &texture,
                &strided,
                base_offset,
                stride,
                &[r1, r2],
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .expect("disjoint batch");

        // Overlapping regions uploaded in one batched call.
        let r3 = Rectangle::new((2, 2).into(), (4, 3).into());
        let r4 = Rectangle::new((4, 3).into(), (4, 3).into());
        renderer
            .upload_regions(
                &texture,
                &strided,
                base_offset,
                stride,
                &[r3, r4],
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .expect("overlapping batch");

        let mapping = renderer
            .copy_texture(
                &texture,
                Rectangle::from_size((w as i32, h as i32).into()),
                Fourcc::Argb8888,
            )
            .expect("copy");
        let got = renderer.map_texture(&mapping).expect("map");
        let in_rect = |x: i32, y: i32, r: Rectangle<i32, BufferCoord>| {
            x >= r.loc.x && x < r.loc.x + r.size.w && y >= r.loc.y && y < r.loc.y + r.size.h
        };
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                let actual = [got[i], got[i + 1], got[i + 2], got[i + 3]];
                let touched = [r1, r2, r3, r4]
                    .iter()
                    .any(|&r| in_rect(x as i32, y as i32, r));
                let expected = if touched {
                    [(x * 20) as u8, (y * 25) as u8, 99, 255]
                } else {
                    bg
                };
                assert_eq!(actual, expected, "pixel ({x},{y}) touched={touched}");
            }
        }
    }
}
