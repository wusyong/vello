// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! The half with a GPU: reads a recorder's words, checks them, and executes the passes.

#![warn(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unreachable,
    clippy::unwrap_used,
    reason = "the words come from a process that isn't trusted"
)]

use super::BatchLimits;
use super::wire::{HEADER, MAX_LAYER_TEXTURES, NO_CHILD, Op, Pass, ROOT, has_coverage, has_paint};
use crate::blend::GpuBlendInstance;
use crate::copy::GpuCopyInstance;
use crate::draw::{ExternalTextureBindings, ExternalTextureRun};
use crate::filter::FilterInstanceData;
use crate::paint::{ExternalSampler, SamplerAddress, SamplerFilter, TextureSourceId};
use crate::render::common::{DataTextureTooLarge, DeviceLimits, ScratchBuffers};
use crate::render::wgpu::passes::strip::StripTargetKind;
use crate::render::wgpu::passes::{Programs, RendererContext};
use crate::render::wgpu::resources::GpuResources;
use crate::schedule::{IntermediateTextureAllocations, IntermediateTextureRequirements};
use crate::strip_blend::StripBlend;
use crate::target::{
    BlendPassBindings, DrawPassTarget, FilterPassBindings, LayerTextureId, RootTarget,
    TextureParity,
};
use crate::util::Ranges;
use crate::{
    ClearSettings, GpuStrip, RenderSettings, RenderSize, RenderTargetConfig, TargetInit,
    TextureBindings,
};
use alloc::vec::Vec;
use bytemuck::Pod;
use hashbrown::HashMap;
use thiserror::Error;
use vello_common::TextureId;
use vello_common::geometry::{RectU16, SizeU16};
use vello_common::image_cache::ImageCache;
use vello_common::multi_atlas::{AtlasConfig, AtlasId};
use wgpu::{CommandEncoder, Device, Texture, TextureView};

/// Why a batch isn't one that a recorder wrote for this player. What came before the operation
/// that is wrong was encoded.
#[derive(Error, Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlayError {
    /// The batch ends in the middle of an operation.
    #[error("the batch ends in the middle of an operation")]
    Truncated,
    /// There is no such operation, pass or kind.
    #[error("unknown {0}")]
    Unknown(&'static str),
    /// An index or a size is outside of what it is in.
    #[error("{0} out of bounds")]
    OutOfBounds(&'static str),
    /// A pass would sample the texture that it draws into.
    #[error("a pass samples its own target")]
    FeedbackLoop,
    /// The batch has more than the player's limits allow.
    #[error("the batch is too large")]
    TooLarge,
    /// The batch draws nothing into one of the targets, whose texture would keep what it had.
    #[error("target {0} isn't drawn")]
    TargetNotDrawn(usize),
}

impl From<DataTextureTooLarge> for PlayError {
    fn from(_: DataTextureTooLarge) -> Self {
        Self::OutOfBounds("a data texture")
    }
}

/// The pipelines that every player of a device shares.
#[derive(Debug)]
pub struct PlayerPrograms {
    device: Device,
    programs: Programs,
}

impl PlayerPrograms {
    /// Create the pipelines, for targets of `target_format`.
    pub fn new(
        device: &Device,
        target_format: wgpu::TextureFormat,
        pipeline_cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let config = RenderTargetConfig {
            format: target_format,
            width: 1,
            height: 1,
        };
        Self {
            device: device.clone(),
            programs: Programs::new(device, &config, pipeline_cache),
        }
    }
}

/// Plays the batches of one [`Recorder`](super::Recorder), created with the same settings.
#[derive(Debug)]
pub struct Player {
    resources: GpuResources,
    scratch_buffers: ScratchBuffers,
    runs: Vec<ExternalTextureRun>,
    /// For each size of a target, its uniforms and the bind groups with them.
    views: HashMap<(u16, u16), (wgpu::Buffer, StripBindGroups)>,
    texture_bind_groups: HashMap<ExternalTextureBindings, wgpu::BindGroup>,
    limits: Limits,
    /// How many commands the batch being played may still have.
    commands_left: u32,
    /// Whether each target of the batch being played was drawn.
    drawn: Vec<bool>,
}

type StripBindGroups = HashMap<(StripTargetKind, Option<LayerTextureId>), wgpu::BindGroup>;

#[derive(Debug, Clone, Copy)]
struct Limits {
    atlas: AtlasConfig,
    texture_size: SizeU16,
    textures: usize,
    target_dimension: u16,
    batch: BatchLimits,
}

/// How many sizes of targets a player keeps the uniforms of: a caller has few, and what isn't
/// trusted must not make them grow without end.
const MAX_VIEWS: usize = 16;

impl Player {
    /// Create a player and its textures, for batches within `limits`.
    pub fn new(
        programs: &PlayerPrograms,
        mut settings: RenderSettings,
        limits: BatchLimits,
    ) -> Self {
        let device = &programs.device;
        let device_limits = DeviceLimits {
            max_texture_dimension_2d: u16::try_from(device.limits().max_texture_dimension_2d)
                .unwrap_or(u16::MAX),
        };
        settings.memory_settings.normalize(&device_limits);
        let atlas = settings.memory_settings.glyph_atlas_config;
        let layers = settings.memory_settings.layers_config;
        let resources = GpuResources::new(
            device,
            &programs.programs,
            &ImageCache::new_with_config(atlas),
            RenderSize {
                width: 1,
                height: 1,
            },
            layers,
            device_limits.resource_texture_dimension_2d(),
        );
        Self {
            resources,
            scratch_buffers: ScratchBuffers::default(),
            runs: Vec::new(),
            views: HashMap::new(),
            texture_bind_groups: HashMap::new(),
            limits: Limits {
                atlas,
                texture_size: layers.max_texture_size,
                textures: layers.max_textures.unwrap_or(MAX_LAYER_TEXTURES),
                target_dimension: device_limits.max_texture_dimension_2d,
                batch: limits,
            },
            commands_left: 0,
            drawn: Vec::new(),
        }
    }

    /// How many bytes of the GPU's memory the player has of its own: the glyph atlas, the layers,
    /// the data of the batches and what uploads them, as large as they have grown. What a driver
    /// adds to them isn't in it.
    pub fn gpu_bytes(&self) -> u64 {
        self.resources.bytes()
    }

    /// Let go of `textures`, which no later batch draws.
    pub fn forget(&mut self, textures: &[TextureId]) {
        self.texture_bind_groups.retain(|bindings, _| {
            !bindings.as_array().iter().any(|source| {
                matches!(source, Some(TextureSourceId::External(id, _)) if textures.contains(id))
            })
        });
    }

    /// Check `words` and encode what they say into `encoder`, which must be submitted.
    ///
    /// Operations name `targets` by their index. Each must be a view of mip level 0 of a texture
    /// of the programs' format, and not one of `texture_bindings`. The batch must draw them all,
    /// each cleared first, so none keeps what its texture had before.
    ///
    /// After an error, the recorder and the player no longer agree on what the player has: use
    /// neither again, and none of the `targets`.
    pub fn play(
        &mut self,
        programs: &PlayerPrograms,
        encoder: &mut CommandEncoder,
        words: &[u32],
        targets: &[TextureView],
        texture_bindings: &TextureBindings,
    ) -> Result<(), PlayError> {
        if size_of_val(words) > self.limits.batch.bytes {
            return Err(PlayError::TooLarge);
        }
        self.commands_left = self.limits.batch.commands;
        self.drawn.clear();
        self.drawn.resize(targets.len(), false);
        self.resources.staging_belt.prepare(&programs.device);
        let mut reader = Reader { words };
        let data = self.data(programs, encoder, &mut reader);
        let mut result = data.map(|_| ());
        if let Ok(data) = data {
            while result.is_ok() && !reader.words.is_empty() {
                result = self.operation(
                    programs,
                    encoder,
                    &mut reader,
                    targets,
                    texture_bindings,
                    &data,
                );
            }
        }
        self.resources
            .staging_belt
            .belt
            .finish_and_recall_on_submit(encoder);
        result?;
        match self.drawn.iter().position(|drawn| !drawn) {
            Some(target) => Err(PlayError::TargetNotDrawn(target)),
            None => Ok(()),
        }
    }

    /// Check and upload the data of the batch's scenes.
    fn data(
        &mut self,
        programs: &PlayerPrograms,
        encoder: &mut CommandEncoder,
        reader: &mut Reader<'_>,
    ) -> Result<Data, PlayError> {
        let [strips, alphas, paints, filters, gradients] = reader.array::<u32, HEADER>()?;
        let strips: &[GpuStrip] = reader.instances(strips)?;
        let alphas = reader.bytes(alphas)?;
        let paints = reader.take(paints as usize)?;
        let filters = reader.take(filters as usize)?;
        let gradients = reader.bytes(gradients)?;

        let columns = alphas.len() as u64 / 4;
        let texels = paints.len() / 4;
        // Together, so that the loop has no way out: one that finds nothing wrong is all there is.
        let mut wrong = false;
        for strip in strips {
            let end =
                u64::from(strip.col_idx_or_rect_frac) + u64::from(strip.dense_width_or_rect_height);
            wrong |= has_coverage(strip) & (end > columns);
            let paint = (strip.paint_and_rect_flag & 0x00ff_ffff) as usize;
            wrong |= has_paint(strip) & (paint >= texels);
        }
        if wrong {
            return Err(PlayError::OutOfBounds("a strip's data"));
        }

        let device = &programs.device;
        let size = size_of_val(strips) as u64;
        if size > device.limits().max_buffer_size {
            return Err(PlayError::OutOfBounds("the strips"));
        }
        let alphas_resized = self.resources.prepare_data(
            device,
            &programs.programs,
            encoder,
            alphas,
            bytemuck::cast_slice(paints),
            bytemuck::cast_slice(filters),
            gradients,
        )?;
        if alphas_resized {
            self.views.clear();
        }
        self.resources.strips_arena.begin_frame(device, size);
        let ranges = Ranges::whole(strips.len());
        let start = if strips.is_empty() {
            0
        } else {
            self.resources
                .upload_strip_pair(encoder, &[], ranges.of(strips))
                .start
        };
        Ok(Data {
            strips: strips.len(),
            start,
        })
    }

    fn operation(
        &mut self,
        programs: &PlayerPrograms,
        encoder: &mut CommandEncoder,
        reader: &mut Reader<'_>,
        targets: &[TextureView],
        texture_bindings: &TextureBindings,
        data: &Data,
    ) -> Result<(), PlayError> {
        spend(&mut self.commands_left, 1)?;
        let op = reader.word()?;
        if op == Op::AtlasClear as u32 {
            let page = reader.word()?;
            let region = self.region(reader)?;
            let texture = self.atlas(page)?.clone();
            self.resources
                .staging_belt
                .upload_texture_region(encoder, &texture, region, None);
        } else if op == Op::AtlasWrite as u32 {
            let pages = reader.word()?;
            self.atlas_pages(programs, pages)?;
            let page = reader.word()?;
            let region = self.region(reader)?;
            let texture = self.atlas(page)?.clone();
            let pixels = reader.take(usize::from(region.width()) * usize::from(region.height()))?;
            self.resources.staging_belt.upload_texture_region(
                encoder,
                &texture,
                region,
                Some(bytemuck::cast_slice(pixels)),
            );
        } else if op == Op::AtlasScene as u32 {
            let pages = reader.word()?;
            self.atlas_pages(programs, pages)?;
            let page = reader.word()?;
            let view = self
                .resources
                .atlas_texture_views
                .get(page as usize)
                .ok_or(PlayError::OutOfBounds("an atlas page"))?
                .clone();
            let (width, height) = self.limits.atlas.atlas_size;
            self.scene(
                programs,
                encoder,
                reader,
                &view,
                RenderSize { width, height },
                Some(AtlasId::new(page)),
                TargetInit::SrcOver,
                texture_bindings,
                data,
            )?;
        } else if op == Op::TargetScene as u32 {
            let index = reader.word()? as usize;
            let (Some(target), Some(drawn)) = (targets.get(index), self.drawn.get_mut(index))
            else {
                return Err(PlayError::OutOfBounds("a target"));
            };
            *drawn = true;
            let [r, g, b, a] = reader.array::<f32, 4>()?.map(|c| {
                if c.is_finite() {
                    c.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            });
            let clear = wgpu::Color {
                r: r.into(),
                g: g.into(),
                b: b.into(),
                a: a.into(),
            };
            let texture = target.texture();
            let size = |side: u32| {
                u16::try_from(side)
                    .ok()
                    .filter(|&side| side <= self.limits.target_dimension)
                    .ok_or(PlayError::OutOfBounds("a target's size"))
            };
            let size = RenderSize {
                width: size(texture.width())?,
                height: size(texture.height())?,
            };
            self.scene_cleared(
                programs,
                encoder,
                reader,
                target,
                size,
                clear,
                texture_bindings,
                data,
            )?;
        } else {
            return Err(PlayError::Unknown("operation"));
        }
        Ok(())
    }

    fn atlas(&self, page: u32) -> Result<&Texture, PlayError> {
        self.resources
            .atlas_textures
            .get(page as usize)
            .ok_or(PlayError::OutOfBounds("an atlas page"))
    }

    fn atlas_pages(&mut self, programs: &PlayerPrograms, pages: u32) -> Result<(), PlayError> {
        if pages as usize > self.limits.atlas.max_atlases {
            return Err(PlayError::OutOfBounds("the atlas"));
        }
        self.resources
            .maybe_create_atlas_textures(&programs.device, pages);
        Ok(())
    }

    /// A region of an atlas page.
    fn region(&self, reader: &mut Reader<'_>) -> Result<RectU16, PlayError> {
        let [x, y, width, height] = reader.array::<u16, 4>()?;
        let end = |start: u16, length: u16, side: u16| {
            start
                .checked_add(length)
                .filter(|&end| length > 0 && end <= side)
                .ok_or(PlayError::OutOfBounds("an atlas region"))
        };
        let (atlas_width, atlas_height) = self.limits.atlas.atlas_size;
        Ok(RectU16::new(
            x,
            y,
            end(x, width, atlas_width)?,
            end(y, height, atlas_height)?,
        ))
    }

    fn scene_cleared(
        &mut self,
        programs: &PlayerPrograms,
        encoder: &mut CommandEncoder,
        reader: &mut Reader<'_>,
        view: &TextureView,
        size: RenderSize,
        clear: wgpu::Color,
        texture_bindings: &TextureBindings,
        data: &Data,
    ) -> Result<(), PlayError> {
        #[expect(clippy::cast_possible_truncation, reason = "it was made of f32s")]
        let [r, g, b, a] = [clear.r, clear.g, clear.b, clear.a].map(|c| c as f32);
        let color = vello_common::color::PremulColor::new([r, g, b, a]).un_premultiply();
        self.scene(
            programs,
            encoder,
            reader,
            view,
            size,
            None,
            TargetInit::Clear(ClearSettings::Viewport { color }),
            texture_bindings,
            data,
        )
    }

    /// Check and encode a scene that is drawn into `view`, a target or the `atlas` page.
    fn scene(
        &mut self,
        programs: &PlayerPrograms,
        encoder: &mut CommandEncoder,
        reader: &mut Reader<'_>,
        view: &TextureView,
        view_size: RenderSize,
        atlas: Option<AtlasId>,
        target_init: TargetInit<'_>,
        texture_bindings: &TextureBindings,
        data: &Data,
    ) -> Result<(), PlayError> {
        let PlayerPrograms { device, programs } = programs;
        let [width, height, layer_width, layer_height] = reader.array::<u16, 4>()?;
        let size = RenderSize { width, height };
        if size != view_size {
            return Err(PlayError::OutOfBounds("a scene's size"));
        }

        let layer_size = SizeU16::from_wh(layer_width, layer_height);
        let [even, odd, scratch] = reader.array::<u32, 3>()?;
        let layer_pages = [even as usize, odd as usize];
        let requirements = IntermediateTextureRequirements {
            size: layer_size,
            allocations: IntermediateTextureAllocations {
                layer_pages,
                scratch: scratch != 0,
            },
        };
        let current = self.resources.texture_size;
        let existing = IntermediateTextureAllocations {
            layer_pages: self.resources.layer_textures.each_ref().map(Vec::len),
            scratch: self.resources.scratch_texture.is_some(),
        };
        let max = self.limits.textures;
        // The textures only grow, and are all of one size.
        if layer_width < current.width()
            || layer_height < current.height()
            || layer_width > self.limits.texture_size.width()
            || layer_height > self.limits.texture_size.height()
            // Each is checked first so that their sum can't overflow.
            || layer_pages.iter().any(|&pages| pages > max)
            || requirements.validate(existing, Some(max)).is_err()
        {
            return Err(PlayError::OutOfBounds("the layer textures"));
        }
        if layer_size != current {
            self.views.clear();
        }
        self.resources
            .prepare_intermediate_textures(device, programs, requirements);

        let dimension = self.resources.resource_texture_dimension_2d;
        let mut target_view = self.views.remove(&(width, height)).unwrap_or_else(|| {
            let buffer =
                GpuResources::create_config_buffer(device, width.into(), height.into(), dimension);
            (buffer, HashMap::new())
        });
        self.swap_view(&mut target_view);

        let root = if atlas.is_some() {
            RootTarget::AtlasLayer
        } else {
            RootTarget::UserSurface
        };
        let mut context = RendererContext {
            programs,
            resources: &mut self.resources,
            device,
            encoder,
            view,
            depth_view: None,
            texture_bindings,
            external_texture_bind_groups: core::mem::take(&mut self.texture_bind_groups),
            scratch_buffers: &mut self.scratch_buffers,
            root_load_op: wgpu::LoadOp::Load,
        };
        context.init_root_clear(target_init, root);
        let result = loop {
            let commands_left = &mut self.commands_left;
            match pass(
                &mut context,
                &mut self.runs,
                commands_left,
                reader,
                root,
                atlas,
                data,
            ) {
                Ok(true) => {}
                Ok(false) => break Ok(()),
                Err(error) => break Err(error),
            }
        };
        context.finish_root_clear();
        self.texture_bind_groups = context.external_texture_bind_groups;
        self.swap_view(&mut target_view);
        if self.views.len() >= MAX_VIEWS {
            self.views.clear();
        }
        self.views.insert((width, height), target_view);
        result
    }

    fn swap_view(&mut self, view: &mut (wgpu::Buffer, StripBindGroups)) {
        core::mem::swap(&mut self.resources.view_config_buffer, &mut view.0);
        core::mem::swap(&mut self.resources.strip_layer_bind_groups, &mut view.1);
    }
}

/// The data of a batch that was uploaded.
#[derive(Debug, Clone, Copy)]
struct Data {
    strips: usize,
    /// Where the strips begin in the arena, in bytes.
    start: u64,
}

/// Take `count` off the commands that are left.
fn spend(commands_left: &mut u32, count: u32) -> Result<(), PlayError> {
    *commands_left = commands_left
        .checked_sub(count)
        .ok_or(PlayError::TooLarge)?;
    Ok(())
}

/// Check and encode a pass; `false` after the last.
fn pass(
    context: &mut RendererContext<'_>,
    runs: &mut Vec<ExternalTextureRun>,
    commands_left: &mut u32,
    reader: &mut Reader<'_>,
    root: RootTarget,
    atlas: Option<AtlasId>,
    data: &Data,
) -> Result<bool, PlayError> {
    let layer = |context: &RendererContext<'_>, id: u32| {
        let parity = match id >> 16 {
            0 => TextureParity::Even,
            1 => TextureParity::Odd,
            _ => return Err(PlayError::OutOfBounds("a layer texture")),
        };
        let page = id & 0xffff;
        context
            .resources
            .layer_textures
            .get(parity.get_parity())
            .and_then(|textures| textures.get(page as usize))
            .ok_or(PlayError::OutOfBounds("a layer texture"))?;
        Ok(LayerTextureId::new(parity, page as u16))
    };
    let kind = reader.word()?;
    if kind == Pass::End as u32 {
        return Ok(false);
    } else if kind == Pass::Draw as u32 {
        let [target, child, run_count, first_strip, strip_count] = reader.array::<u32, 5>()?;
        spend(commands_left, run_count.saturating_add(1))?;
        if (first_strip as usize).saturating_add(strip_count as usize) > data.strips {
            return Err(PlayError::OutOfBounds("a pass's strips"));
        }
        let target = if target == ROOT {
            DrawPassTarget::Root(root)
        } else {
            DrawPassTarget::Layer(layer(context, target)?)
        };
        let child = if child == NO_CHILD {
            None
        } else {
            let child = layer(context, child)?;
            if target == DrawPassTarget::Layer(child) {
                return Err(PlayError::FeedbackLoop);
            }
            Some(child)
        };
        runs.clear();
        for _ in 0..run_count {
            let run = external_texture_run(context, reader, atlas)?;
            // Runs are in order and the first begins with the first strip.
            let previous = runs.last().map(|run| run.strips_start);
            if previous.map_or(run.strips_start != 0, |previous| {
                run.strips_start < previous
            }) || run.strips_start > strip_count as usize
            {
                return Err(PlayError::OutOfBounds("a run of strips"));
            }
            runs.push(run);
        }
        if strip_count > 0 {
            let size = size_of::<GpuStrip>() as u64;
            let start = data.start + u64::from(first_strip) * size;
            let range = start..start + u64::from(strip_count) * size;
            context.encode_strip_pass(range, 0, strip_count, runs, target, child);
        }
    } else if kind == Pass::Clear as u32 {
        spend(commands_left, 1)?;
        let [target, count] = reader.array::<u32, 2>()?;
        let target = layer(context, target)?;
        let rects: &[[u16; 4]] = reader.instances(count)?;
        let rects: Vec<RectU16> = rects
            .iter()
            .filter(|[x0, y0, x1, y1]| x0 < x1 && y0 < y1)
            .map(|&[x0, y0, x1, y1]| RectU16::new(x0, y0, x1, y1))
            .collect();
        context.clear_pass_inner(
            DrawPassTarget::Layer(target),
            ClearSettings::Rects {
                color: vello_common::color::AlphaColor::TRANSPARENT,
                rects: &rects,
            },
        );
    } else if kind == Pass::Blend as u32 {
        spend(commands_left, 1)?;
        let [target, child, count] = reader.array::<u32, 3>()?;
        let target = layer(context, target)?;
        let child = layer(context, child)?;
        if target.texture_parity == child.texture_parity {
            return Err(PlayError::FeedbackLoop);
        }
        if context.resources.scratch_texture.is_none() {
            return Err(PlayError::OutOfBounds("the scratch texture"));
        }
        let instances: &[GpuBlendInstance] = reader.instances(count)?;
        if !instances.is_empty() {
            context.scratch_buffers.blend_instances.clear();
            context
                .scratch_buffers
                .blend_instances
                .extend_from_slice(instances);
            context.encode_blend_pass(BlendPassBindings::new(target, child));
        }
    } else if kind == Pass::Filter as u32 {
        let [target, temporary, phases] = reader.array::<u32, 3>()?;
        let target = layer(context, target)?;
        let temporary = layer(context, temporary)?;
        if target.texture_parity == temporary.texture_parity {
            return Err(PlayError::FeedbackLoop);
        }
        let bindings = FilterPassBindings::new(target, temporary);
        context.ensure_filter_bind_groups(bindings);
        for _ in 0..phases {
            let [copies, steps] = reader.array::<u32, 2>()?;
            spend(commands_left, steps.saturating_add(1))?;
            let copies: &[GpuCopyInstance] = reader.instances(copies)?;
            if !copies.is_empty() {
                // Only the filters that need the original have one.
                if context.resources.scratch_texture.is_none() {
                    return Err(PlayError::OutOfBounds("the scratch texture"));
                }
                context.encode_filter_copy(bindings, copies);
            }
            for step in 0..steps {
                let count = reader.word()?;
                let instances: &[FilterInstanceData] = reader.instances(count)?;
                if !instances.is_empty() {
                    context.encode_filter_step(bindings, step as usize, instances);
                }
            }
        }
    } else {
        return Err(PlayError::Unknown("pass"));
    }
    Ok(true)
}

fn external_texture_run(
    context: &RendererContext<'_>,
    reader: &mut Reader<'_>,
    atlas: Option<AtlasId>,
) -> Result<ExternalTextureRun, PlayError> {
    let [strips_start, kind, low, high, blend] = reader.array::<u32, 5>()?;
    let source = match kind & 0xff {
        0 => None,
        1 => {
            let page = AtlasId::new(low);
            if low as usize >= context.resources.atlas_texture_views.len() {
                return Err(PlayError::OutOfBounds("an atlas page"));
            }
            if atlas == Some(page) {
                return Err(PlayError::FeedbackLoop);
            }
            Some(TextureSourceId::Atlas(page))
        }
        2 => {
            let id = TextureId(u64::from(low) | u64::from(high) << 32);
            if !context.texture_bindings.contains(id) {
                return Err(PlayError::OutOfBounds("a texture"));
            }
            let address = |address| match address {
                0 => Ok(SamplerAddress::Pad),
                1 => Ok(SamplerAddress::Repeat),
                2 => Ok(SamplerAddress::Reflect),
                _ => Err(PlayError::Unknown("sampler")),
            };
            Some(TextureSourceId::External(
                id,
                ExternalSampler {
                    filter: match (kind >> 8) & 0xff {
                        0 => SamplerFilter::Nearest,
                        1 => SamplerFilter::Linear,
                        _ => return Err(PlayError::Unknown("sampler")),
                    },
                    address_x: address((kind >> 16) & 0xff)?,
                    address_y: address(kind >> 24)?,
                },
            ))
        }
        _ => return Err(PlayError::Unknown("texture")),
    };
    Ok(ExternalTextureRun {
        bindings: ExternalTextureBindings::new([source]),
        blend: StripBlend::from_u32(blend).ok_or(PlayError::Unknown("blend mode"))?,
        strips_start: strips_start as usize,
    })
}

/// Reads words from the front.
struct Reader<'a> {
    words: &'a [u32],
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u32], PlayError> {
        let (taken, rest) = self
            .words
            .split_at_checked(count)
            .ok_or(PlayError::Truncated)?;
        self.words = rest;
        Ok(taken)
    }

    fn word(&mut self) -> Result<u32, PlayError> {
        let [word] = self.array()?;
        Ok(word)
    }

    fn array<T: Pod, const N: usize>(&mut self) -> Result<[T; N], PlayError> {
        const { assert!((size_of::<T>() * N).is_multiple_of(4), "whole words") };
        let words = self.take(size_of::<T>() * N / 4)?;
        let values: &[T] = bytemuck::cast_slice(words);
        values.try_into().map_err(|_error| PlayError::Truncated)
    }

    fn instances<T: Pod>(&mut self, count: u32) -> Result<&'a [T], PlayError> {
        const {
            assert!(
                size_of::<T>().is_multiple_of(4) && align_of::<T>() <= 4,
                "whole words"
            );
        };
        let words = (count as usize)
            .checked_mul(size_of::<T>() / 4)
            .ok_or(PlayError::Truncated)?;
        Ok(bytemuck::cast_slice(self.take(words)?))
    }

    /// `len` bytes padded to whole words.
    fn bytes(&mut self, len: u32) -> Result<&'a [u8], PlayError> {
        let len = len as usize;
        let words = self.take(len.div_ceil(4))?;
        let bytes: &[u8] = bytemuck::cast_slice(words);
        bytes.get(..len).ok_or(PlayError::Truncated)
    }
}
