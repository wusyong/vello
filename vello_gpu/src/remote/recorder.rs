// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! The half without a GPU: prepares scenes and writes their passes.

use super::BatchLimits;
use super::wire::{
    HEADER, MAX_LAYER_TEXTURES, NO_CHILD, Op, Pass, ROOT, has_coverage, has_paint, len, put,
    put_bytes,
};
use crate::blend::{BlendStrip, GpuBlendInstance};
use crate::draw::ExternalTextureRun;
use crate::filter::FilterPassPlan;
use crate::paint::{SamplerAddress, SamplerFilter, TextureSourceId};
use crate::render::common::{
    DeviceLimits, GpuEncodedPaint, ScenePreparer, encode_external_texture_paint,
};
use crate::resources::PixmapImages;
use crate::schedule::round::BlendOp;
use crate::schedule::{Backend, IntermediateTextureAllocations};
use crate::target::{
    BlendPassBindings, DrawPassBindings, DrawPassTarget, FilterPassBindings, LayerTextureId,
    RootTarget,
};
use crate::util::RangedSlice;
use crate::{
    ClearSettings, GpuStrip, RenderError, RenderSettings, RenderSize, Resources, Scene, TargetInit,
};
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::convert::Infallible;
#[cfg(feature = "text")]
use glifo::atlas::PendingClearRect;
use vello_common::TextureId;
use vello_common::color::{AlphaColor, Srgb};
use vello_common::geometry::{RectU16, SizeU16};
use vello_common::image_cache::ImageCache;
use vello_common::pixmap::Pixmap;

/// Prepares scenes without a GPU, for a [`Player`](super::Player) created with the same settings.
///
/// The recorder keeps track of the textures that the player has: every batch must be played, in
/// the order they were recorded. If one is not, both must be replaced with new ones, and so must
/// the [`Resources`].
#[derive(Debug)]
pub struct Recorder {
    scene_preparer: ScenePreparer,
    /// The size of the player's intermediate textures.
    texture_size: SizeU16,
    /// The intermediate textures that the player has.
    allocations: IntermediateTextureAllocations,
    limits: BatchLimits,
    batch: Batch,
    /// Where evicted glyphs were in the atlas, to be cleared before new ones are drawn there: a full
    /// atlas loses thousands at once, which may not all fit into the batch.
    #[cfg(feature = "text")]
    clears: Vec<PendingClearRect>,
}

/// What was recorded since the last batch was finished: the data of all its scenes together, so
/// that a player uploads it at once, and the operations.
#[derive(Debug, Default)]
struct Batch {
    strips: Vec<GpuStrip>,
    alphas: Vec<u8>,
    paints: Vec<u32>,
    filters: Vec<u32>,
    operations: Vec<u32>,
    /// How many commands they are ([`BatchLimits::commands`]).
    commands: u32,
}

/// Where a batch was before a scene.
#[derive(Debug, Default, Clone, Copy)]
struct Mark {
    strips: usize,
    alphas: usize,
    paints: usize,
    filters: usize,
    operations: usize,
    commands: u32,
}

impl Batch {
    fn mark(&self) -> Mark {
        Mark {
            strips: self.strips.len(),
            alphas: self.alphas.len(),
            paints: self.paints.len(),
            filters: self.filters.len(),
            operations: self.operations.len(),
            commands: self.commands,
        }
    }

    /// Take back what was recorded after `mark`.
    fn truncate(&mut self, mark: Mark) {
        self.strips.truncate(mark.strips);
        self.alphas.truncate(mark.alphas);
        self.paints.truncate(mark.paints);
        self.filters.truncate(mark.filters);
        self.operations.truncate(mark.operations);
        self.commands = mark.commands;
    }
}

impl Recorder {
    /// Create a recorder and its persistent resources, for a player with the same `limits` whose
    /// device's textures are at most `max_texture_dimension_2d` texels wide and high.
    pub fn new(
        mut settings: RenderSettings,
        limits: BatchLimits,
        max_texture_dimension_2d: u16,
    ) -> (Self, Resources) {
        let device_limits = DeviceLimits {
            max_texture_dimension_2d,
        };
        let layers = &mut settings.memory_settings.layers_config;
        layers.max_textures.get_or_insert(MAX_LAYER_TEXTURES);
        let (mut scene_preparer, resources) = ScenePreparer::new(&mut settings, &device_limits);
        // All of the ramps are part of a batch that has a new one: with colors that change all the
        // time, every batch has as many as are retained.
        scene_preparer.gradient_cache = scene_preparer
            .gradient_cache
            .with_retained_size(limits.bytes / 16);
        let recorder = Self {
            texture_size: scene_preparer.layers_config.min_texture_size,
            scene_preparer,
            allocations: IntermediateTextureAllocations::default(),
            limits,
            batch: Batch::default(),
            #[cfg(feature = "text")]
            clears: Vec::new(),
        };

        (recorder, resources)
    }

    /// The [commands](BatchLimits::commands) recorded since the last batch.
    pub fn commands(&self) -> u32 {
        self.batch.commands
    }

    /// How large in bytes the batch would be that has what was recorded since the last one.
    pub fn size(&self) -> usize {
        let Batch {
            strips,
            alphas,
            paints,
            filters,
            operations,
            commands: _,
        } = &self.batch;
        HEADER * size_of::<u32>()
            + size_of_val(&strips[..])
            + alphas.len()
            + size_of_val(&paints[..])
            + size_of_val(&filters[..])
            + size_of_val(&operations[..])
            + self.ramps().len()
    }

    /// The gradients' ramps, if the player doesn't have them yet. They are texels, thus words.
    fn ramps(&self) -> &[u8] {
        let gradients = &self.scene_preparer.gradient_cache;
        if gradients.has_changed() {
            gradients.luts()
        } else {
            &[]
        }
    }

    /// Append the batch to `words`: what was recorded since the last one.
    pub fn finish(&mut self, words: &mut Vec<u32>) {
        let ramps = self.ramps();
        let Batch {
            strips,
            alphas,
            paints,
            filters,
            operations,
            commands: _,
        } = &self.batch;
        words.extend([
            len(strips.len()),
            len(alphas.len()),
            len(paints.len()),
            len(filters.len()),
            len(ramps.len()),
        ]);
        put(words, strips);
        put_bytes(words, alphas);
        words.extend_from_slice(paints);
        words.extend_from_slice(filters);
        put_bytes(words, ramps);
        words.extend_from_slice(operations);
        let gradients = &mut self.scene_preparer.gradient_cache;
        if !gradients.is_empty() {
            gradients.mark_synced();
        }
        self.batch.truncate(Mark::default());
    }

    /// Record the operations that clear the `target`th target, `size` texels large, to `clear`
    /// and render `scene` into it.
    ///
    /// `texture_size` returns the size of a texture that the player will have a binding for.
    ///
    /// After an error the target isn't drawn, and the player must have it drawn by another scene of
    /// the batch, or not be given it. What else was recorded still has to be played, the scene's
    /// new glyphs included. After [`RenderError::BatchTooLarge`], the scene may fit into the next
    /// batch; if this one has no other, it never will.
    ///
    /// [`RenderError::GlyphsNotDrawn`] is not like the others: the batch can't be played, and all is
    /// to be replaced as if it hadn't been. New glyphs being too much for the batch is one of them, so
    /// it is better finished long before it is full.
    pub fn record(
        &mut self,
        scene: &Scene,
        resources: &mut Resources,
        target: u32,
        size: RenderSize,
        clear: AlphaColor<Srgb>,
        texture_size: impl Fn(TextureId) -> Option<(u16, u16)>,
    ) -> Result<(), RenderError> {
        if self.batch.operations.is_empty() {
            // Later, it would move the ramps of the scenes recorded already.
            self.scene_preparer.gradient_cache.maintain();
        }
        // Half of the batch at most, so that there is room for the glyphs that go there.
        #[cfg(feature = "text")]
        let half = BatchLimits {
            commands: self.limits.commands / 2,
            bytes: self.limits.bytes / 2,
        };
        #[cfg(feature = "text")]
        while let Some(rect) = self.clears.last().copied() {
            let mark = self.batch.mark();
            self.atlas_clear(rect.page_index, [rect.x, rect.y], rect.width, rect.height);
            if self.is_past(half) {
                self.batch.truncate(mark);
                return Err(RenderError::BatchTooLarge);
            }
            self.clears.pop();
        }
        let mut recording = self;
        #[cfg(feature = "text")]
        resources.before_render(
            &mut recording,
            |recording, scene, atlas_count, atlas_config, atlas_id| {
                let (width, height) = atlas_config.atlas_size;
                recording.batch.commands += 1;
                recording.batch.operations.extend([
                    Op::AtlasScene as u32,
                    atlas_count,
                    atlas_id.as_u32(),
                ]);
                let dummy = recording
                    .scene_preparer
                    .dummy_image_cache
                    .take()
                    .expect("dummy image cache must exist");
                let result = recording.scene(
                    scene,
                    RenderSize { width, height },
                    &dummy,
                    None,
                    TargetInit::SrcOver,
                    RootTarget::AtlasLayer,
                    &texture_size,
                );
                recording.scene_preparer.dummy_image_cache = Some(dummy);
                result.map_err(|error| RenderError::GlyphsNotDrawn(Box::new(error)))
            },
            |recording, image_cache, upload, x, y| {
                recording.atlas_write(image_cache, upload.image_id, &upload.pixmap, [x, y]);
                Ok(())
            },
        )?;
        resources.upload_pixmaps(
            &mut recording,
            &scene.encoded_paints,
            |recording, atlas_id, offset, width, height| {
                recording.atlas_clear(atlas_id.as_u32(), offset, width, height);
                Ok::<(), RenderError>(())
            },
            |recording, image_cache, image_id, pixmap| {
                let offset = image_cache.get(image_id).unwrap().offset;
                recording.atlas_write(image_cache, image_id, pixmap, offset);
                Ok(())
            },
        )?;

        if recording.is_past(recording.limits) {
            let error = Box::new(RenderError::BatchTooLarge);
            return Err(RenderError::GlyphsNotDrawn(error));
        }

        let mark = recording.batch.mark();
        let textures = (recording.texture_size, recording.allocations);
        let ramps = recording.scene_preparer.gradient_cache.mark();
        recording.batch.commands += 1;
        recording
            .batch
            .operations
            .extend([Op::TargetScene as u32, target]);
        put(
            &mut recording.batch.operations,
            &clear.premultiply().components,
        );
        let mut result = recording.scene(
            scene,
            size,
            &resources.image_cache,
            Some(&resources.pixmap_images),
            TargetInit::Clear(ClearSettings::Viewport { color: clear }),
            RootTarget::UserSurface,
            &texture_size,
        );
        if recording.is_past(recording.limits) {
            result = Err(RenderError::BatchTooLarge);
        }
        if result.is_err() {
            // Nothing of this scene: what came before it is in the atlas now.
            recording.batch.truncate(mark);
            (recording.texture_size, recording.allocations) = textures;
            recording.scene_preparer.gradient_cache.take_back(ramps);
        }

        #[cfg(feature = "text")]
        resources.after_render(&mut recording, |recording, rect| {
            recording.clears.push(*rect);
            Ok::<(), RenderError>(())
        })?;
        result
    }

    fn is_past(&self, limits: BatchLimits) -> bool {
        self.commands() > limits.commands || self.size() > limits.bytes
    }

    fn atlas_clear(&mut self, atlas: u32, [x, y]: [u16; 2], width: u16, height: u16) {
        self.batch.commands += 1;
        let words = &mut self.batch.operations;
        words.extend([Op::AtlasClear as u32, atlas]);
        put(words, &[x, y, width, height]);
    }

    fn atlas_write(
        &mut self,
        image_cache: &ImageCache,
        image_id: vello_common::paint::ImageId,
        pixmap: &Pixmap,
        [x, y]: [u16; 2],
    ) {
        let resource = image_cache.get(image_id).expect("Image resource not found");
        self.batch.commands += 1;
        let words = &mut self.batch.operations;
        words.extend([
            Op::AtlasWrite as u32,
            len(image_cache.atlas_count()),
            resource.atlas_id.as_u32(),
        ]);
        put(words, &[x, y, pixmap.width(), pixmap.height()]);
        put_bytes(words, pixmap.data_as_u8_slice());
    }

    /// Record what a scene operation has after its target: the sizes and the passes.
    fn scene(
        &mut self,
        scene: &Scene,
        size: RenderSize,
        image_cache: &ImageCache,
        pixmap_images: Option<&PixmapImages>,
        target_init: TargetInit<'_>,
        root: RootTarget,
        texture_size: &impl Fn(TextureId) -> Option<(u16, u16)>,
    ) -> Result<(), RenderError> {
        let recorder = self;
        let schedule = recorder.scene_preparer.prepare(
            scene,
            image_cache,
            pixmap_images,
            target_init,
            root,
            RectU16::visible_scene_bounds(
                scene.recorder.scene_size,
                SizeU16::from_wh(size.width, size.height),
                (0, 0),
            ),
            false,
            recorder.texture_size,
            recorder.allocations,
            |id, image, region| {
                let (width, height) =
                    texture_size(id).ok_or(RenderError::MissingTextureBinding(id))?;
                Ok(encode_external_texture_paint(image, region, width, height))
            },
        )?;
        let intermediate = schedule.intermediate_texture_requirements();
        recorder.texture_size = intermediate.size;
        recorder.allocations = intermediate.allocations.combine(recorder.allocations);

        let preparer = &mut recorder.scene_preparer;
        let batch = &mut recorder.batch;
        put(
            &mut batch.operations,
            &[
                size.width,
                size.height,
                intermediate.size.width(),
                intermediate.size.height(),
            ],
        );
        let [even, odd] = intermediate.allocations.layer_pages.map(len);
        batch
            .operations
            .extend([even, odd, u32::from(intermediate.allocations.scratch)]);

        // Where this scene's data begins in the batch's: in columns of four values of coverage, and
        // in texels of four words.
        let bases = Bases {
            alphas: len(batch.alphas.len() / 4),
            paints: len(batch.paints.len() / 4),
            filters: len(batch.filters.len() / 4),
        };
        let storage = scene.strip_storage.borrow();
        batch.alphas.extend_from_slice(&storage.alphas);
        batch
            .alphas
            .resize(batch.alphas.len().next_multiple_of(4), 0);
        for paint in &preparer.encoded_paints {
            put_bytes(&mut batch.paints, GpuEncodedPaint::as_bytes(paint));
        }
        put_bytes(
            &mut batch.filters,
            preparer.schedule_storage.filter_context.as_bytes(),
        );

        crate::schedule::execute(
            &mut PassWriter {
                words: &mut batch.operations,
                strips: &mut batch.strips,
                bases,
                texture_size: intermediate.size,
                commands: &mut batch.commands,
            },
            &mut preparer.schedule_storage,
            schedule,
            root,
        )
        .unwrap_or_else(|error| match error {});
        batch.operations.push(Pass::End as u32);

        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct Bases {
    alphas: u32,
    paints: u32,
    filters: u32,
}

/// Writes each pass where a renderer would encode it.
struct PassWriter<'a> {
    words: &'a mut Vec<u32>,
    strips: &'a mut Vec<GpuStrip>,
    bases: Bases,
    texture_size: SizeU16,
    commands: &'a mut u32,
}

fn layer(id: LayerTextureId) -> u32 {
    u32::from(id.texture_parity) << 16 | u32::from(id.page_index)
}

impl Backend for PassWriter<'_> {
    type Error = Infallible;

    fn opaque_draw_pass(
        &mut self,
        _strips: &[GpuStrip],
        _external_texture_runs: &[ExternalTextureRun],
    ) -> Result<(), Self::Error> {
        unreachable!("scenes are prepared without a depth buffer")
    }

    fn draw_pass(
        &mut self,
        strips: RangedSlice<'_, GpuStrip>,
        external_texture_runs: &[ExternalTextureRun],
        bindings: DrawPassBindings,
    ) -> Result<(), Self::Error> {
        self.words.extend([
            Pass::Draw as u32,
            match bindings.target {
                DrawPassTarget::Root(_) => ROOT,
                DrawPassTarget::Layer(id) => layer(id),
            },
            bindings.child.map_or(NO_CHILD, layer),
            len(external_texture_runs.len()),
            len(self.strips.len()),
            len(strips.len()),
        ]);
        for run in external_texture_runs {
            let [source] = run.bindings.as_array();
            let (kind, low, high) = match source {
                None => (0, 0, 0),
                Some(TextureSourceId::Atlas(id)) => (1, id.as_u32(), 0),
                Some(TextureSourceId::External(TextureId(id), sampler)) => {
                    let address = |address| match address {
                        SamplerAddress::Pad => 0,
                        SamplerAddress::Repeat => 1,
                        SamplerAddress::Reflect => 2,
                    };
                    let kind = 2
                        | u32::from(sampler.filter == SamplerFilter::Linear) << 8
                        | address(sampler.address_x) << 16
                        | address(sampler.address_y) << 24;
                    #[expect(clippy::cast_possible_truncation, reason = "the two halves")]
                    (kind, id as u32, (id >> 32) as u32)
                }
            };
            self.words
                .extend([len(run.strips_start), kind, low, high, run.blend as u32]);
        }
        let Bases { alphas, paints, .. } = self.bases;
        for strips in strips.slices() {
            self.strips.extend(strips.iter().map(|strip| {
                let mut strip = *strip;
                if has_coverage(&strip) {
                    strip.col_idx_or_rect_frac += alphas;
                }
                if has_paint(&strip) {
                    strip.paint_and_rect_flag += paints;
                }
                strip
            }));
        }
        *self.commands += 1 + len(external_texture_runs.len());
        Ok(())
    }

    fn clear_pass(&mut self, target: LayerTextureId, rects: &[RectU16]) -> Result<(), Self::Error> {
        self.words
            .extend([Pass::Clear as u32, layer(target), len(rects.len())]);
        for rect in rects {
            put(self.words, &[rect.x0, rect.y0, rect.x1, rect.y1]);
        }
        *self.commands += 1;
        Ok(())
    }

    fn blend_pass(
        &mut self,
        blends: RangedSlice<'_, BlendOp>,
        blend_strips: &[BlendStrip],
        bindings: BlendPassBindings,
    ) -> Result<(), Self::Error> {
        let target = bindings.target();
        let child = bindings.layer_id(target.texture_parity.opposite());
        self.words
            .extend([Pass::Blend as u32, layer(target), layer(child), 0]);
        let count = self.words.len() - 1;
        let mut instances = 0;
        GpuBlendInstance::for_each(blends, blend_strips, self.texture_size, |mut instance| {
            instance.geometry_alpha_col_idx += self.bases.alphas;
            put(self.words, &[instance]);
            instances += 1;
        });
        self.words[count] = instances;
        *self.commands += 1;
        Ok(())
    }

    fn filter_pass(
        &mut self,
        plan: &FilterPassPlan,
        bindings: FilterPassBindings,
    ) -> Result<(), Self::Error> {
        self.words.extend([
            Pass::Filter as u32,
            layer(bindings.target()),
            layer(bindings.temporary()),
            len(plan.phases().len()),
        ]);
        for phase in plan.phases() {
            let copies = phase.copy_pass().unwrap_or(&[]);
            self.words
                .extend([len(copies.len()), len(phase.steps().count())]);
            put(self.words, copies);
            *self.commands += 1;
            for step in phase.steps() {
                self.words.push(len(step.len()));
                *self.commands += 1;
                for instance in step {
                    let mut instance = *instance;
                    instance.filter_data_offset += self.bases.filters;
                    put(self.words, &[instance]);
                }
            }
        }
        Ok(())
    }
}
