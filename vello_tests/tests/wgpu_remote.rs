// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for rendering in two halves, with batches that a recorder didn't write as they are too.

use crate::renderer::{lock_wgpu_tests, shared_wgpu_device_queue};
use crate::util::{filter_chain, layout_glyphs_noto_colr, layout_glyphs_roboto};
use glifo::Glyph;
use std::sync::Arc;
use vello_common::TextureId;
use vello_common::color::AlphaColor;
use vello_common::color::palette::css::{BLUE, GOLD, REBECCA_PURPLE, TOMATO, TRANSPARENT, WHITE};
use vello_common::draw::{FillDraw, Layer};
use vello_common::filter_effects::{EdgeMode, FilterPrimitive};
use vello_common::geometry::SizeU16;
use vello_common::kurbo::{Affine, Circle, Rect, Shape};
use vello_common::multi_atlas::AtlasConfig;
use vello_common::paint::{Image, ImageSource, Paint, TextureRegion};
use vello_common::peniko::{
    BlendMode, Blob, Compose, FontData, Gradient, ImageQuality, ImageSampler, Mix,
};
use vello_gpu::remote::{BatchLimits, PlayError, Player, PlayerPrograms, Recorder};
use vello_gpu::{
    LayersConfig, MemorySettings, RenderError, RenderOptions, RenderSettings, RenderSize,
    RenderTarget, RenderTargetConfig, Renderer, Resources, Scene, TextureBindings,
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SIZE: u16 = 100;
const TEXTURE: TextureId = TextureId(7);
const TEXTURE_SIZE: u16 = 16;
const LIMITS: BatchLimits = BatchLimits {
    commands: 1000,
    bytes: 16 << 20,
};

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    programs: PlayerPrograms,
    bindings: TextureBindings,
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl Gpu {
    fn new() -> Self {
        let guard = lock_wgpu_tests();
        let (device, queue) = shared_wgpu_device_queue();
        let texture = texture(&device, TEXTURE_SIZE, TEXTURE_SIZE);
        let pixels: Vec<u8> = (0..u32::from(TEXTURE_SIZE) * u32::from(TEXTURE_SIZE))
            .flat_map(|i| [(i * 7) as u8, (i * 3) as u8, 90, 255])
            .collect();
        queue.write_texture(
            texture.as_image_copy(),
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(u32::from(TEXTURE_SIZE) * 4),
                rows_per_image: None,
            },
            texture.size(),
        );
        let mut bindings = TextureBindings::new();
        bindings.insert(TEXTURE, view(&texture));
        Self {
            programs: PlayerPrograms::new(&device, FORMAT, None),
            device,
            queue,
            bindings,
            _guard: guard,
        }
    }

    fn halves(&self) -> (Recorder, Resources, Player) {
        let settings = RenderSettings::default();
        let (recorder, resources) = Recorder::new(settings.clone(), LIMITS, self.max_side());
        let player = Player::new(&self.programs, settings, LIMITS);
        (recorder, resources, player)
    }

    fn max_side(&self) -> u16 {
        u16::try_from(self.device.limits().max_texture_dimension_2d).unwrap()
    }

    fn targets(&self, count: usize) -> Vec<wgpu::Texture> {
        (0..count)
            .map(|_| texture(&self.device, SIZE, SIZE))
            .collect()
    }

    fn play(
        &self,
        player: &mut Player,
        words: &[u32],
        targets: &[wgpu::Texture],
    ) -> Result<(), PlayError> {
        let views: Vec<_> = targets.iter().map(view).collect();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let result = player.play(&self.programs, &mut encoder, words, &views, &self.bindings);
        self.queue.submit([encoder.finish()]);
        result
    }

    fn pixels(&self, texture: &wgpu::Texture) -> Vec<u8> {
        let row = (texture.width() * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row) * u64::from(texture.height()),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let mapped = buffer.slice(..).get_mapped_range().unwrap();
        mapped
            .chunks(row as usize)
            .flat_map(|line| &line[..texture.width() as usize * 4])
            .copied()
            .collect()
    }
}

fn texture(device: &wgpu::Device, width: u16, height: u16) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: width.into(),
            height: height.into(),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

/// How many kinds of scenes there are.
const SCENES: usize = 6;

/// The `kind`th scene, which between them have every kind of pass and paint.
fn scene(kind: usize, resources: &mut Resources) -> Scene {
    let mut scene = Scene::new(SIZE, SIZE);
    let all = Rect::new(0.0, 0.0, 100.0, 100.0);
    let circle = Circle::new((50.0, 50.0), 35.0).to_path(0.1);
    match kind {
        0 => {
            let gradient = Gradient::new_linear((10.0, 0.0), (90.0, 60.0))
                .with_stops(&[TOMATO, GOLD, BLUE][..]);
            scene.fill(FillDraw::new(all, WHITE));
            scene.fill(FillDraw::new(&circle, &gradient));
        }
        1 => {
            let (font, glyphs) = layout_glyphs_roboto("Two halves", 20.0);
            scene
                .glyph_run(resources, &font, BLUE, Affine::translate((2.0, 40.0)))
                .font_size(20.0)
                .atlas_cache(true)
                .fill_glyphs(glyphs.into_iter())
                .unwrap();
        }
        2 => {
            let blur = filter_chain([FilterPrimitive::GaussianBlur {
                std_deviation_x: 6.0,
                std_deviation_y: 3.0,
                edge_mode: EdgeMode::None,
            }]);
            scene.push_layer(Layer::default().with_filter(blur), Affine::IDENTITY);
            scene.fill(FillDraw::new(&circle, REBECCA_PURPLE));
            scene.pop_layer();
            let shadow = filter_chain([FilterPrimitive::DropShadow {
                dx: 4.0,
                dy: 6.0,
                std_deviation: 2.0,
                color: BLUE,
                edge_mode: EdgeMode::None,
            }]);
            scene.push_layer(Layer::default().with_filter(shadow), Affine::IDENTITY);
            scene.fill(FillDraw::new(Rect::new(30.0, 30.0, 60.0, 50.0), GOLD));
            scene.pop_layer();
            fill_texture(&mut scene, ImageQuality::Low, 52.0);
        }
        3 => {
            scene.fill(FillDraw::new(all, GOLD));
            for i in 0..3 {
                let blend = BlendMode::new(Mix::Multiply, Compose::SrcOver);
                let layer = Layer::default().with_blend_mode(blend).with_opacity(0.8);
                scene.push_layer(layer, Affine::IDENTITY);
                scene.fill(FillDraw::new(
                    &Circle::new((30.0 + 15.0 * f64::from(i), 50.0), 25.0).to_path(0.1),
                    TOMATO,
                ));
            }
            for _ in 0..3 {
                scene.pop_layer();
            }
        }
        4 => {
            for (quality, x) in [(ImageQuality::Low, 5.0), (ImageQuality::Medium, 52.0)] {
                fill_texture(&mut scene, quality, x);
            }
        }
        _ => {
            let (font, glyphs) = layout_glyphs_noto_colr("✅👀", 30.0);
            scene
                .glyph_run(resources, &font, BLUE, Affine::translate((8.0, 60.0)))
                .font_size(30.0)
                .atlas_cache(true)
                .fill_glyphs(glyphs.into_iter())
                .unwrap();
        }
    }
    scene
}

fn fill_texture(scene: &mut Scene, quality: ImageQuality, x: f64) {
    let paint = Paint::from(Image {
        image: ImageSource::external_texture(TEXTURE, TextureRegion::Full, false),
        sampler: ImageSampler {
            quality,
            ..Default::default()
        },
    })
    .with_transform(Affine::translate((x, 20.0)) * Affine::scale(2.7));
    scene.fill(FillDraw::new(Rect::new(x, 20.0, x + 43.0, 63.0), &paint));
}

/// The size of a scene that has the player's textures grow.
const LARGE: u16 = 1200;

/// A scene of `size` with a layer as large.
fn one_layer(size: u16) -> Scene {
    let side = f64::from(size);
    let mut scene = Scene::new(size, size);
    let half = Layer::default().with_opacity(0.5);
    scene.push_layer(half, Affine::IDENTITY);
    scene.fill(FillDraw::new(Rect::new(0.0, 0.0, side, side), GOLD));
    scene.fill(FillDraw::new(Rect::new(0.0, 0.0, side, 9.0), BLUE));
    scene.pop_layer();
    scene
}

/// A scene with much coverage.
fn many_edges() -> Scene {
    let center = f64::from(LARGE) / 2.0;
    let mut scene = Scene::new(LARGE, LARGE);
    for i in 0..400 {
        let circle = Circle::new((center, center), 200.0 + f64::from(i));
        scene.fill(FillDraw::new(&circle.to_path(0.1), GOLD));
    }
    scene
}

/// A scene of `count` gradients that no other `first` has, each with a ramp of its own.
fn gradients(first: u32, count: u32) -> Scene {
    let mut scene = Scene::new(SIZE, SIZE);
    for i in 0..count {
        let [_, r, g, b] = (first * count + i).to_be_bytes();
        let color = AlphaColor::from_rgb8(r, g, b);
        let gradient = Gradient::new_linear((0.0, 0.0), (100.0, 0.0))
            .with_stops(&[color, GOLD, TOMATO, BLUE, color][..]);
        let y = f64::from(i % u32::from(SIZE));
        scene.fill(FillDraw::new(Rect::new(0.0, y, 100.0, y + 1.0), &gradient));
    }
    scene
}

fn record_scene(
    recorder: &mut Recorder,
    resources: &mut Resources,
    target: u32,
    scene: &Scene,
) -> Result<(), RenderError> {
    let size = RenderSize {
        width: scene.width(),
        height: scene.height(),
    };
    recorder.record(scene, resources, target, size, TRANSPARENT, |id| {
        (id == TEXTURE).then_some((TEXTURE_SIZE, TEXTURE_SIZE))
    })
}

fn record_one(
    recorder: &mut Recorder,
    resources: &mut Resources,
    target: u32,
    kind: usize,
) -> Result<(), RenderError> {
    let scene = scene(kind, resources);
    record_scene(recorder, resources, target, &scene)
}

/// Records a batch with one of each of `kinds`.
fn record(recorder: &mut Recorder, resources: &mut Resources, kinds: &[usize]) -> Vec<u32> {
    for (target, &kind) in kinds.iter().enumerate() {
        let target = u32::try_from(target).unwrap();
        record_one(recorder, resources, target, kind).unwrap();
    }
    let mut words = Vec::new();
    recorder.finish(&mut words);
    words
}

/// What a renderer draws for the `kind`th scene must be in `played`.
fn assert_rendered(gpu: &Gpu, kind: usize, played: &wgpu::Texture) {
    let config = RenderTargetConfig {
        format: FORMAT,
        width: SIZE,
        height: SIZE,
    };
    let (mut renderer, mut resources) = Renderer::new(&gpu.device, &gpu.queue, &config);
    let scene = scene(kind, &mut resources);
    let target = texture(&gpu.device, SIZE, SIZE);
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    renderer
        .render(
            &scene,
            &mut resources,
            &mut encoder,
            RenderTarget {
                view: &view(&target),
                depth_view: None,
            },
            &gpu.bindings,
            RenderOptions::default(),
        )
        .unwrap();
    gpu.queue.submit([encoder.finish()]);
    let (played, rendered) = (gpu.pixels(played), gpu.pixels(&target));
    assert!(
        rendered.iter().any(|&byte| byte != 0),
        "scene {kind} is empty"
    );
    let differences = played.iter().zip(&rendered).map(|(a, b)| a.abs_diff(*b));
    assert!(differences.max().unwrap() <= 1, "scene {kind} differs");
}

#[test]
fn remote_batches_draw_what_a_renderer_draws() {
    let gpu = Gpu::new();
    let (mut recorder, mut resources, mut player) = gpu.halves();
    // Twice, the glyphs in the atlas the second time.
    for kinds in [[0, 1, 2, 3, 4, 5], [5, 1, 3, 0, 2, 4]] {
        let words = record(&mut recorder, &mut resources, &kinds);
        let targets = gpu.targets(SCENES);
        gpu.play(&mut player, &words, &targets).unwrap();
        for (&kind, played) in kinds.iter().zip(&targets) {
            assert_rendered(&gpu, kind, played);
        }
    }
}

#[test]
fn remote_player_draws_on_when_its_textures_grow() {
    /// The scenes with layers, between which the textures grow.
    const LAYERS: [usize; 2] = [3, 2];
    for large in [one_layer(LARGE), many_edges()] {
        let gpu = Gpu::new();
        let (mut recorder, mut resources, mut player) = gpu.halves();
        let words = record(&mut recorder, &mut resources, &LAYERS[..1]);
        gpu.play(&mut player, &words, &gpu.targets(1)).unwrap();

        record_scene(&mut recorder, &mut resources, 0, &large).unwrap();
        let mut words = Vec::new();
        recorder.finish(&mut words);
        let target = texture(&gpu.device, LARGE, LARGE);
        gpu.play(&mut player, &words, &[target]).unwrap();

        let words = record(&mut recorder, &mut resources, &LAYERS[1..]);
        let targets = gpu.targets(1);
        gpu.play(&mut player, &words, &targets).unwrap();
        assert_rendered(&gpu, LAYERS[1], &targets[0]);
    }
}

/// What a player says it has must be all that it has, as that is how whoever has many players knows
/// where the GPU's memory is.
#[test]
fn remote_player_tells_how_many_bytes_it_has() {
    /// The side of an atlas page, and that of a layer texture.
    const PAGE: u16 = 256;
    const LAYER: u16 = 128;
    /// A strip's.
    const STRIP: u64 = 24;
    let gpu = Gpu::new();
    let memory_settings = MemorySettings {
        glyph_atlas_config: AtlasConfig {
            atlas_size: (PAGE, PAGE),
            ..AtlasConfig::default()
        },
        layers_config: LayersConfig {
            min_texture_size: SizeU16::new(LAYER),
            ..LayersConfig::default()
        },
    };
    let settings = RenderSettings::default().with_memory_settings(memory_settings);
    let rgba = |side: u16| u64::from(side) * u64::from(side) * 4;
    // The data of a batch are in textures as wide as this, by what a texel of each has.
    let row = |texel: u64| u64::from(gpu.max_side().min(4096)) * texel;
    let rows = |bytes: u64, texel| bytes.div_ceil(row(texel)).max(1) * row(texel);

    let filters = |resources: &mut Resources| {
        let mut scene = scene(2, resources);
        for _ in 0..1500 {
            let blur = filter_chain([FilterPrimitive::GaussianBlur {
                std_deviation_x: 1.0,
                std_deviation_y: 1.0,
                edge_mode: EdgeMode::None,
            }]);
            scene.push_layer(Layer::default().with_filter(blur), Affine::IDENTITY);
            scene.fill(FillDraw::new(Rect::new(0.0, 0.0, 9.0, 9.0), GOLD));
            scene.pop_layer();
        }
        scene
    };
    // Each has one of what a player has grow: with it, how many pages of glyphs there are, and
    // how many textures for layers, the scratch texture too, of what size.
    type Made<'a> = &'a dyn Fn(&mut Resources) -> Scene;
    let scenes: [(Made<'_>, u64, u64, u16); 7] = [
        (&|resources| scene(4, resources), 0, 0, LAYER),
        (&|_| many_edges(), 0, 0, LAYER),
        (&|_| gradients(0, 3000), 0, 0, LAYER),
        (&|resources| text("abc", resources), 1, 0, LAYER),
        (&|_| one_layer(SIZE), 0, 1, LAYER),
        (&|_| one_layer(LARGE), 0, 1, LARGE),
        (&filters, 0, 3, LAYER),
    ];
    let mut grown = [false; 5];
    for (index, (make, pages, layers, side)) in scenes.into_iter().enumerate() {
        let limits = BatchLimits {
            commands: 1 << 20,
            bytes: 64 << 20,
        };
        let (mut recorder, mut resources) = Recorder::new(settings.clone(), limits, gpu.max_side());
        let mut player = Player::new(&gpu.programs, settings.clone(), limits);
        // A texel for the place of a texture that there isn't.
        let least = 4 + 3 * row(16) + row(4);
        assert_eq!(player.gpu_bytes(), least, "before the first batch");

        let scene = make(&mut resources);
        record_scene(&mut recorder, &mut resources, 0, &scene).unwrap();
        let mut words = Vec::new();
        recorder.finish(&mut words);
        let target = texture(&gpu.device, scene.width(), scene.height());
        gpu.play(&mut player, &words, &[target]).unwrap();
        // What a batch begins with: how many strips, bytes and words there are.
        let [strips, alphas, paints, filters, gradients] =
            [words[0], words[1], words[2] * 4, words[3] * 4, words[4]].map(u64::from);
        let data = [
            strips * STRIP,
            rows(alphas, 16),
            rows(paints, 16),
            rows(filters, 16),
            rows(gradients, 4),
        ];
        let grows = [0, row(16), row(16), row(16), row(4)];
        for ((grown, data), least) in grown.iter_mut().zip(data).zip(grows) {
            *grown |= data > least;
        }
        let expected = 4 + data.iter().sum::<u64>() + pages * rgba(PAGE) + layers * rgba(side);
        // Each upload of the first batch has a buffer, and those of the next share one that is
        // twice as large as all of them, which takes the place of the others.
        let uploads = player.gpu_bytes() - expected;
        let uploaded: u64 = data.iter().filter(|data| !grows.contains(data)).sum();
        assert!(uploads >= uploaded, "scene {index}, {uploads}");
        let again = texture(&gpu.device, scene.width(), scene.height());
        gpu.play(&mut player, &words, &[again]).unwrap();
        let uploads = 2 * uploads;
        assert_eq!(
            player.gpu_bytes(),
            expected + uploads,
            "scene {index}, {data:?}"
        );
    }
    assert_eq!(grown, [true; 5], "what no scene has grow isn't tested");
}

#[test]
fn remote_player_wants_every_target_drawn() {
    let gpu = Gpu::new();
    let (mut recorder, mut resources, mut player) = gpu.halves();
    let words = record(&mut recorder, &mut resources, &[0, 0]);
    let result = gpu.play(&mut player, &words, &gpu.targets(3));
    assert_eq!(result, Err(PlayError::TargetNotDrawn(2)));
}

#[test]
fn remote_halves_agree_on_how_large_a_batch_is() {
    let gpu = Gpu::new();
    let (mut recorder, mut resources, _) = gpu.halves();
    for kind in 0..SCENES {
        let target = u32::try_from(kind).unwrap();
        record_one(&mut recorder, &mut resources, target, kind).unwrap();
    }
    let limits = BatchLimits {
        commands: recorder.commands(),
        bytes: recorder.size(),
    };
    let mut words = Vec::new();
    recorder.finish(&mut words);
    assert_eq!(limits.bytes, size_of_val(&words[..]));
    assert_eq!(recorder.commands(), 0);

    let play = |commands, bytes| {
        let limits = BatchLimits { commands, bytes };
        let mut player = Player::new(&gpu.programs, RenderSettings::default(), limits);
        gpu.play(&mut player, &words, &gpu.targets(SCENES))
    };
    let BatchLimits { commands, bytes } = limits;
    assert_eq!(play(commands, bytes), Ok(()));
    assert_eq!(play(commands - 1, bytes), Err(PlayError::TooLarge));
    assert_eq!(play(commands, bytes - 1), Err(PlayError::TooLarge));
}

#[test]
fn remote_batches_stay_small_however_many_gradients_there_were() {
    /// As many bytes as 64 of the gradients' ramps, which a batch has a few of.
    const LIMITS: BatchLimits = BatchLimits {
        commands: 1000,
        bytes: 64 * 4096,
    };
    const GRADIENTS: u32 = 3;
    let gpu = Gpu::new();
    let settings = RenderSettings::default();
    let (mut recorder, mut resources) = Recorder::new(settings.clone(), LIMITS, gpu.max_side());
    let mut player = Player::new(&gpu.programs, settings, LIMITS);
    let mut sizes = Vec::new();
    for batch in 0..100 {
        // One that is there all along, whose ramp moves as others go.
        record_one(&mut recorder, &mut resources, 0, 0).unwrap();
        let changing = gradients(batch, GRADIENTS);
        record_scene(&mut recorder, &mut resources, 1, &changing).unwrap();
        let mut words = Vec::new();
        recorder.finish(&mut words);
        sizes.push(size_of_val(&words[..]));
        let targets = gpu.targets(2);
        gpu.play(&mut player, &words, &targets).unwrap();
        if batch % 33 == 0 {
            assert_rendered(&gpu, 0, &targets[0]);
        }
    }
    let largest = *sizes.iter().max().unwrap();
    assert!(largest < LIMITS.bytes / 4, "{sizes:?}");
}

#[test]
fn remote_recorder_takes_back_the_ramps_of_a_scene_that_is_too_much() {
    let gpu = Gpu::new();
    let limits = BatchLimits {
        commands: 1000,
        bytes: 64 * 4096,
    };
    let new = || Recorder::new(RenderSettings::default(), limits, gpu.max_side());
    let finish = |recorder: &mut Recorder| {
        let mut words = Vec::new();
        recorder.finish(&mut words);
        words
    };
    let (mut recorder, mut resources) = new();
    let (mut other, mut other_resources) = new();
    // Before and after the player has the ramps of the first.
    for _ in 0..2 {
        for (recorder, resources) in [
            (&mut recorder, &mut resources),
            (&mut other, &mut other_resources),
        ] {
            record_one(recorder, resources, 0, 0).unwrap();
        }
        let size = recorder.size();
        let result = record_scene(&mut recorder, &mut resources, 1, &gradients(0, 100));
        assert!(matches!(result, Err(RenderError::BatchTooLarge)));
        assert_eq!(recorder.size(), size);
        // As if there had only been the first, and so is what is drawn with new ramps.
        assert_eq!(finish(&mut recorder), finish(&mut other));
        let few = gradients(1, 3);
        record_scene(&mut recorder, &mut resources, 0, &few).unwrap();
        record_scene(&mut other, &mut other_resources, 0, &few).unwrap();
        assert_eq!(finish(&mut recorder), finish(&mut other));
    }
}

#[test]
fn remote_recorder_takes_back_a_scene_that_is_too_much() {
    /// The scene with the most kinds of data and passes.
    const FILTERS: usize = 2;
    let gpu = Gpu::new();
    let (large, small) = (one_layer(LARGE), one_layer(SIZE));
    for large in [None, Some(&large)] {
        let record_both = |limits| {
            let settings = RenderSettings::default();
            let (mut recorder, mut resources) = Recorder::new(settings, limits, gpu.max_side());
            record_one(&mut recorder, &mut resources, 0, 0).unwrap();
            let one = (recorder.commands(), recorder.size());
            let second = match large {
                Some(scene) => record_scene(&mut recorder, &mut resources, 1, scene),
                None => record_one(&mut recorder, &mut resources, 1, FILTERS),
            };
            (recorder, resources, one, second)
        };
        let (recorder, _, one, second) = record_both(LIMITS);
        second.unwrap();
        let (commands, bytes) = (recorder.commands(), recorder.size());
        assert!(one.0 < commands && one.1 < bytes);
        record_both(BatchLimits { commands, bytes }).3.unwrap();

        for (commands, bytes) in [(commands - 1, bytes), (commands, bytes - 1)] {
            let limits = BatchLimits { commands, bytes };
            let (mut recorder, mut resources, one, second) = record_both(limits);
            assert!(matches!(second, Err(RenderError::BatchTooLarge)));
            assert_eq!((recorder.commands(), recorder.size()), one);

            // As if there had only been the first scene, in the next batch too.
            let (mut other, mut other_resources, mut player) = gpu.halves();
            let mut words = Vec::new();
            recorder.finish(&mut words);
            assert_eq!(words, record(&mut other, &mut other_resources, &[0]));
            gpu.play(&mut player, &words, &gpu.targets(1)).unwrap();
            let [words, others] = [
                (&mut recorder, &mut resources),
                (&mut other, &mut other_resources),
            ]
            .map(|(recorder, resources)| {
                record_scene(recorder, resources, 0, &small).unwrap();
                let mut words = Vec::new();
                recorder.finish(&mut words);
                words
            });
            assert_eq!(words, others);
            gpu.play(&mut player, &words, &gpu.targets(1)).unwrap();
        }
    }
}

/// `text`, each of its glyphs kept in the atlas.
fn text(text: &str, resources: &mut Resources) -> Scene {
    let (font, glyphs) = layout_glyphs_roboto(text, 12.0);
    let mut scene = Scene::new(SIZE, SIZE);
    scene
        .glyph_run(resources, &font, BLUE, Affine::translate((4.0, 60.0)))
        .font_size(12.0)
        .atlas_cache(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
    scene
}

/// An atlas that is full loses many glyphs at once. Clearing where they were takes commands too,
/// which must not have a batch refused, nor new glyphs drawn over the old.
#[test]
fn remote_batches_with_evicted_glyphs_keep_to_their_limits() {
    const TEXTS: [&str; 5] = [
        "abcdefghijkl",
        "mnopqrstuvwx",
        "yzABCDEFGHIJ",
        "KLMNOPQRSTUV",
        "WXYZ01234567",
    ];
    let gpu = Gpu::new();
    let memory_settings = MemorySettings {
        glyph_atlas_config: AtlasConfig {
            max_atlases: 1,
            atlas_size: (64, 64),
            ..AtlasConfig::default()
        },
        ..MemorySettings::default()
    };
    let settings = RenderSettings::default().with_memory_settings(memory_settings);
    let text_commands = |limits| {
        let (mut recorder, mut resources) = Recorder::new(settings.clone(), limits, gpu.max_side());
        let scene = text(TEXTS[0], &mut resources);
        let recorded = record_scene(&mut recorder, &mut resources, 0, &scene);
        (recorded, recorder.commands())
    };
    let (recorded, commands) = text_commands(LIMITS);
    recorded.unwrap();
    // The new glyphs alone are too much: there is no going on without them.
    let one = BatchLimits {
        commands: 1,
        ..LIMITS
    };
    let (recorded, _) = text_commands(one);
    assert!(matches!(recorded, Err(RenderError::GlyphsNotDrawn(_))));

    // Room for a text and its glyphs, and for some of the glyphs that made room for them.
    let limits = BatchLimits {
        commands: commands * 2,
        ..LIMITS
    };
    let (mut recorder, mut resources) = Recorder::new(settings.clone(), limits, gpu.max_side());
    let mut player = Player::new(&gpu.programs, settings, limits);
    let (mut other, mut other_resources, mut other_player) = gpu.halves();
    let mut full = 0;
    for round in 0..3 {
        for string in TEXTS {
            let targets = gpu.targets(1);
            // A scene for each try, as glyphs are only drawn once it is recorded.
            for tries in 0.. {
                assert!(tries < 8, "{string} never fits");
                let scene = text(string, &mut resources);
                let recorded = record_scene(&mut recorder, &mut resources, 0, &scene);
                assert!(matches!(recorded, Ok(()) | Err(RenderError::BatchTooLarge)));
                if recorded.is_err() {
                    assert!(
                        recorder.commands() <= limits.commands / 2,
                        "the clears' share"
                    );
                }
                let mut words = Vec::new();
                recorder.finish(&mut words);
                let targets = if recorded.is_ok() { &targets[..] } else { &[] };
                gpu.play(&mut player, &words, targets).unwrap();
                match recorded {
                    Ok(()) => break,
                    Err(_) => full += 1,
                }
            }
            let expected = gpu.targets(1);
            let scene = text(string, &mut other_resources);
            record_scene(&mut other, &mut other_resources, 0, &scene).unwrap();
            let mut words = Vec::new();
            other.finish(&mut words);
            gpu.play(&mut other_player, &words, &expected).unwrap();
            let (drawn, expected) = (gpu.pixels(&targets[0]), gpu.pixels(&expected[0]));
            assert!(expected.iter().any(|&byte| byte != 0));
            let most = drawn.iter().zip(&expected).map(|(a, b)| a.abs_diff(*b));
            // Glyphs without room in the atlas are drawn as paths, at their own place in a pixel.
            assert!(most.max().unwrap() <= 64, "{string} in round {round}");
        }
    }
    assert!(full > 0);
}

/// Glyphs that are kept in the atlas but weren't drawn into it would be missing from later scenes
/// too, so they aren't an error like a scene's own.
#[test]
fn remote_recorder_tells_glyphs_that_failed_from_a_scene_that_did() {
    const FONT: &[u8] = include_bytes!("../../assets/colr_test_glyphs/test_glyphs-glyf_colr_1.ttf");
    let gpu = Gpu::new();
    let mut memory_settings = MemorySettings::default();
    memory_settings.layers_config.max_textures = Some(0);
    let settings = RenderSettings::default().with_memory_settings(memory_settings);
    let (mut recorder, mut resources) = Recorder::new(settings, LIMITS, gpu.max_side());
    let layers = record_scene(&mut recorder, &mut resources, 0, &one_layer(SIZE));
    assert!(matches!(layers, Err(RenderError::IntermediateTexture(_))));
    // The font's glyphs that composite.
    let glyphs = (8..161).map(|id| Glyph { id, x: 0.0, y: 0.0 });
    let mut scene = Scene::new(SIZE, SIZE);
    scene
        .glyph_run(
            &mut resources,
            &FontData::new(Blob::new(Arc::new(FONT)), 0),
            BLUE,
            Affine::translate((8.0, 60.0)),
        )
        .font_size(30.0)
        .atlas_cache(true)
        .fill_glyphs(glyphs)
        .unwrap();
    let glyphs = record_scene(&mut recorder, &mut resources, 0, &scene);
    assert!(matches!(glyphs, Err(RenderError::GlyphsNotDrawn(_))));
}

/// The parts of a batch, as a recorder writes them.
#[derive(Default)]
struct Batch {
    strips: Vec<[u32; 6]>,
    alphas: [u32; 1],
    paints: Vec<u32>,
    operations: Vec<u32>,
}

const ATLAS_CLEAR: u32 = 1;
const ATLAS_WRITE: u32 = 2;
const ATLAS_SCENE: u32 = 3;
const TARGET_SCENE: u32 = 4;
const END: u32 = 0;
const DRAW: u32 = 1;
const CLEAR: u32 = 2;
const BLEND: u32 = 3;
const FILTER: u32 = 4;
/// The target of a draw pass that isn't a layer texture; as a child, none.
const NONE: u32 = u32::MAX;
/// The first layer textures of both parities.
const EVEN: u32 = 0;
const ODD: u32 = 1 << 16;

const ATLAS_SIDE: u16 = 64;
const LAYER_SIDE: u16 = 512;

fn pair(low: u16, high: u16) -> u32 {
    u32::from(low) | u32::from(high) << 16
}

impl Batch {
    fn words(&self) -> Vec<u32> {
        let mut words = vec![self.strips.len() as u32, 4, self.paints.len() as u32, 0, 0];
        words.extend(self.strips.iter().flatten());
        words.extend(self.alphas);
        words.extend(&self.paints);
        words.extend(&self.operations);
        words
    }

    /// Two strips of one color.
    fn strips(mut self) -> Self {
        let strip = [0, pair(8, 0), 0, 0xff00_00ff, 0, 0];
        self.strips.extend([strip; 2]);
        self
    }

    fn operation(mut self, words: &[u32]) -> Self {
        self.operations.extend(words);
        self
    }

    /// A scene for the first target, with one layer texture of each parity.
    fn scene(self, passes: &[u32]) -> Self {
        let layers = [pair(LAYER_SIDE, LAYER_SIDE), 1, 1, 0];
        self.scene_with(0, pair(SIZE, SIZE), layers, passes)
    }

    fn scene_with(self, target: u32, size: u32, layers: [u32; 4], passes: &[u32]) -> Self {
        self.operation(&[TARGET_SCENE, target, 0, 0, 0, 0, size])
            .operation(&layers)
            .operation(passes)
            .operation(&[END])
    }
}

#[test]
fn remote_player_refuses_what_is_wrong() {
    use PlayError::{FeedbackLoop, OutOfBounds, Truncated, Unknown};

    let gpu = Gpu::new();
    let batch = || Batch::default().strips();
    // A draw of both strips with one run of them.
    let blended_run = |run: [u32; 4], blend: u32| {
        let mut words = vec![DRAW, NONE, NONE, 1, 0, 2];
        words.extend(run);
        words.push(blend);
        words
    };
    let run = |run| blended_run(run, 0);
    let atlas_scene = |pages, page, passes: &[u32]| {
        let side = pair(ATLAS_SIDE, ATLAS_SIDE);
        let layer = pair(LAYER_SIDE, LAYER_SIDE);
        batch()
            .operation(&[ATLAS_SCENE, pages, page, side, layer, 0, 0, 0])
            .operation(passes)
            .operation(&[END])
            .scene(&[])
    };
    let write = |pages, page, region: [u16; 4], texels: usize| {
        let [x, y, width, height] = region;
        batch()
            .operation(&[ATLAS_WRITE, pages, page, pair(x, y), pair(width, height)])
            .operation(&vec![0; texels])
    };
    let strip = |strip: [u32; 6]| Batch {
        strips: vec![strip],
        paints: vec![0; 4],
        ..Batch::default()
    };
    let texture = TEXTURE.0 as u32;
    let filter_copy = {
        let mut words = vec![FILTER, EVEN, ODD, 1, 1, 0];
        words.extend([0; 32]);
        words
    };

    let wrong = |what| Err(OutOfBounds(what));
    let cases = [
        // What is right, for the wrong ones that follow.
        ("nothing drawn", batch().scene(&[]), Ok(())),
        (
            "all of the strips",
            batch().scene(&[DRAW, NONE, NONE, 0, 0, 2]),
            Ok(()),
        ),
        ("a texture", batch().scene(&run([0, 2, texture, 0])), Ok(())),
        (
            "the last blend mode",
            batch().scene(&blended_run([0, 0, 0, 0], 8)),
            Ok(()),
        ),
        (
            "a blend mode there isn't",
            batch().scene(&blended_run([0, 0, 0, 0], 9)),
            Err(Unknown("blend mode")),
        ),
        (
            "an atlas page",
            atlas_scene(2, 1, &run([0, 1, 0, 0])),
            Ok(()),
        ),
        (
            "all of an atlas page",
            write(1, 0, [0, 0, 64, 64], 64 * 64).scene(&run([0, 1, 0, 0])),
            Ok(()),
        ),
        (
            "all of the coverage",
            strip([0, pair(4, 1), 0, 0, 0, 0]).scene(&[]),
            Ok(()),
        ),
        (
            "the last paint",
            strip([0, pair(4, 0), 0, 0, 1 << 26, 0]).scene(&[]),
            Ok(()),
        ),
        (
            "all layer textures",
            batch().scene_with(
                0,
                pair(SIZE, SIZE),
                [pair(LAYER_SIDE, LAYER_SIDE), 2, 1, 1],
                &[],
            ),
            Ok(()),
        ),
        (
            "all layer textures, without the scratch one",
            batch().scene_with(
                0,
                pair(SIZE, SIZE),
                [pair(LAYER_SIDE, LAYER_SIDE), 2, 2, 0],
                &[],
            ),
            Ok(()),
        ),
        // The data.
        (
            "coverage past the end",
            strip([0, pair(4, 1), 1, 0, 0, 0]).scene(&[]),
            wrong("a strip's data"),
        ),
        (
            "coverage past all numbers",
            strip([0, pair(4, 1), u32::MAX, 0, 0, 0]).scene(&[]),
            wrong("a strip's data"),
        ),
        (
            "a paint past the end",
            strip([0, pair(4, 0), 0, 0, 1 << 26 | 1, 0]).scene(&[]),
            wrong("a strip's data"),
        ),
        // Operations.
        (
            "operation",
            batch().operation(&[9]),
            Err(Unknown("operation")),
        ),
        (
            "no operation",
            batch().operation(&[0]),
            Err(Unknown("operation")),
        ),
        (
            "an atlas page that isn't there",
            batch().operation(&[ATLAS_CLEAR, 0, 0, pair(1, 1)]),
            wrong("an atlas page"),
        ),
        (
            "too many atlas pages",
            write(3, 0, [0, 0, 1, 1], 1),
            wrong("the atlas"),
        ),
        (
            "a write to an atlas page that isn't there",
            write(1, 1, [0, 0, 1, 1], 1),
            wrong("an atlas page"),
        ),
        (
            "too wide a write",
            write(1, 0, [1, 0, 64, 1], 64),
            wrong("an atlas region"),
        ),
        (
            "too high a write",
            write(1, 0, [0, 1, 1, 64], 64),
            wrong("an atlas region"),
        ),
        (
            "a write past all numbers",
            write(1, 0, [u16::MAX, 0, 2, 1], 2),
            wrong("an atlas region"),
        ),
        (
            "a write of nothing",
            write(1, 0, [0, 0, 0, 1], 0),
            wrong("an atlas region"),
        ),
        (
            "a write without all its pixels",
            write(1, 0, [0, 0, 8, 8], 63),
            Err(Truncated),
        ),
        (
            "too many atlas pages for a scene",
            atlas_scene(3, 0, &[]),
            wrong("the atlas"),
        ),
        (
            "a scene for an atlas page that isn't there",
            atlas_scene(1, 1, &[]),
            wrong("an atlas page"),
        ),
        (
            "an atlas page drawn into itself",
            atlas_scene(1, 0, &run([0, 1, 0, 0])),
            Err(FeedbackLoop),
        ),
        // Scenes.
        (
            "a target that isn't there",
            batch().scene_with(
                1,
                pair(SIZE, SIZE),
                [pair(LAYER_SIDE, LAYER_SIDE), 0, 0, 0],
                &[],
            ),
            wrong("a target"),
        ),
        (
            "a scene larger than its target",
            batch().scene_with(
                0,
                pair(SIZE, SIZE + 1),
                [pair(LAYER_SIDE, LAYER_SIDE), 0, 0, 0],
                &[],
            ),
            wrong("a scene's size"),
        ),
        (
            "too many layer textures",
            batch().scene_with(
                0,
                pair(SIZE, SIZE),
                [pair(LAYER_SIDE, LAYER_SIDE), 2, 3, 0],
                &[],
            ),
            wrong("the layer textures"),
        ),
        (
            "too many layer textures, with the scratch one",
            batch().scene_with(
                0,
                pair(SIZE, SIZE),
                [pair(LAYER_SIDE, LAYER_SIDE), 2, 2, 1],
                &[],
            ),
            wrong("the layer textures"),
        ),
        (
            "too many layer textures, with those there are",
            batch()
                .scene_with(
                    0,
                    pair(SIZE, SIZE),
                    [pair(LAYER_SIDE, LAYER_SIDE), 0, 3, 1],
                    &[],
                )
                .scene_with(
                    0,
                    pair(SIZE, SIZE),
                    [pair(LAYER_SIDE, LAYER_SIDE), 1, 0, 0],
                    &[],
                ),
            wrong("the layer textures"),
        ),
        (
            "more layer textures than can be counted",
            batch().scene_with(
                0,
                pair(SIZE, SIZE),
                [pair(LAYER_SIDE, LAYER_SIDE), u32::MAX, u32::MAX, 1],
                &[],
            ),
            wrong("the layer textures"),
        ),
        (
            "too high layer textures",
            batch().scene_with(
                0,
                pair(SIZE, SIZE),
                [pair(LAYER_SIDE, LAYER_SIDE + 1), 1, 1, 0],
                &[],
            ),
            wrong("the layer textures"),
        ),
        (
            "too wide layer textures",
            batch().scene_with(
                0,
                pair(SIZE, SIZE),
                [pair(LAYER_SIDE + 1, LAYER_SIDE), 1, 1, 0],
                &[],
            ),
            wrong("the layer textures"),
        ),
        (
            "smaller layer textures than before",
            batch().scene_with(
                0,
                pair(SIZE, SIZE),
                [pair(LAYER_SIDE - 1, LAYER_SIDE), 1, 1, 0],
                &[],
            ),
            wrong("the layer textures"),
        ),
        // Passes.
        ("pass", batch().scene(&[5]), Err(Unknown("pass"))),
        (
            "too many strips",
            batch().scene(&[DRAW, NONE, NONE, 0, 1, 2]),
            wrong("a pass's strips"),
        ),
        (
            "strips past all numbers",
            batch().scene(&[DRAW, NONE, NONE, 0, u32::MAX, u32::MAX]),
            wrong("a pass's strips"),
        ),
        (
            "a layer that isn't there",
            batch().scene(&[DRAW, EVEN + 1, NONE, 0, 0, 2]),
            wrong("a layer texture"),
        ),
        (
            "a child that isn't there",
            batch().scene(&[DRAW, NONE, ODD + 1, 0, 0, 2]),
            wrong("a layer texture"),
        ),
        (
            "a layer of no parity",
            batch().scene(&[DRAW, 2 << 16, NONE, 0, 0, 2]),
            wrong("a layer texture"),
        ),
        (
            "a layer drawn into itself",
            batch().scene(&[DRAW, ODD, ODD, 0, 0, 2]),
            Err(FeedbackLoop),
        ),
        (
            "strips without a run",
            batch().scene(&run([1, 0, 0, 0])),
            wrong("a run of strips"),
        ),
        (
            "runs out of order",
            batch().scene(&[
                DRAW, NONE, NONE, 3, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0,
            ]),
            wrong("a run of strips"),
        ),
        (
            "a run past the strips",
            batch().scene(&[DRAW, NONE, NONE, 2, 0, 2, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0]),
            wrong("a run of strips"),
        ),
        (
            "a kind of texture",
            batch().scene(&run([0, 3, 0, 0])),
            Err(Unknown("texture")),
        ),
        (
            "a filter of a texture",
            batch().scene(&run([0, 2 | 2 << 8, texture, 0])),
            Err(Unknown("sampler")),
        ),
        (
            "what is left of a texture",
            batch().scene(&run([0, 2 | 3 << 16, texture, 0])),
            Err(Unknown("sampler")),
        ),
        (
            "what is above a texture",
            batch().scene(&run([0, 2 | 3 << 24, texture, 0])),
            Err(Unknown("sampler")),
        ),
        (
            "a texture that isn't there",
            batch().scene(&run([0, 2, texture, 1])),
            wrong("a texture"),
        ),
        (
            "an atlas page to draw that isn't there",
            batch().scene(&run([0, 1, 0, 0])),
            wrong("an atlas page"),
        ),
        (
            "a layer to clear that isn't there",
            batch().scene(&[CLEAR, EVEN + 1, 0]),
            wrong("a layer texture"),
        ),
        (
            "a blend of layers of one parity",
            batch().scene(&[BLEND, EVEN, EVEN, 0]),
            Err(FeedbackLoop),
        ),
        (
            "a blend without the scratch texture",
            batch().scene(&[BLEND, EVEN, ODD, 0]),
            wrong("the scratch texture"),
        ),
        (
            "a filter of layers of one parity",
            batch().scene(&[FILTER, ODD, ODD, 0]),
            Err(FeedbackLoop),
        ),
        (
            "a filter without the scratch texture",
            batch().scene(&filter_copy),
            wrong("the scratch texture"),
        ),
    ];

    let side = SizeU16::new(LAYER_SIDE);
    let settings = RenderSettings::default().with_memory_settings(MemorySettings {
        glyph_atlas_config: AtlasConfig {
            max_atlases: 2,
            atlas_size: (ATLAS_SIDE, ATLAS_SIDE),
            ..AtlasConfig::default()
        },
        layers_config: LayersConfig {
            max_textures: Some(4),
            min_texture_size: side,
            max_texture_size: side,
        },
    });
    let targets = gpu.targets(1);
    for (name, batch, expected) in cases {
        let mut player = Player::new(&gpu.programs, settings.clone(), LIMITS);
        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = gpu.play(&mut player, &batch.words(), &targets);
        assert_eq!(result, expected, "{name}");
        let error = pollster::block_on(scope.pop());
        assert!(error.is_none(), "{name}: {error:?}");
    }

    // Each word that is missing is noticed.
    let words = batch().scene(&run([0, 2, texture, 0])).words();
    for end in 0..words.len() {
        let mut player = Player::new(&gpu.programs, settings.clone(), LIMITS);
        let result = gpu.play(&mut player, &words[..end], &targets);
        let operations = words.len() - Batch::default().scene(&run([0; 4])).operations.len();
        let expected = if end == operations {
            PlayError::TargetNotDrawn(0)
        } else {
            Truncated
        };
        assert_eq!(result, Err(expected), "{end} words");
    }
}

/// Numbers that look random, the same each run.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, end: usize) -> usize {
        usize::try_from(self.next() % end as u64).unwrap()
    }
}

/// Changes a few of `words` as something that isn't a recorder might.
fn damage(words: &mut Vec<u32>, operations: usize, numbers: &mut Numbers) {
    for _ in 0..=numbers.below(3) {
        // Mostly the operations, which are few among the data.
        let from = match numbers.below(8) {
            0 => 0,
            1 => {
                // The lengths at the start.
                let i = numbers.below(5);
                words[i] = words[i]
                    .wrapping_add(numbers.below(9) as u32)
                    .wrapping_sub(4);
                continue;
            }
            _ => operations.min(words.len() - 1),
        };
        let at = from + numbers.below(words.len() - from);
        match numbers.below(7) {
            0 => words[at] = numbers.next() as u32,
            1 => words[at] = u32::MAX,
            2 => words[at] = 0,
            3 => {
                words[at] = words[at]
                    .wrapping_add(numbers.below(5) as u32)
                    .wrapping_sub(2);
            }
            4 => words[at] ^= 1 << numbers.below(32),
            5 => {
                let other = from + numbers.below(words.len() - from);
                words.swap(at, other);
            }
            _ => words.truncate(at.max(5)),
        }
    }
}

/// Where the operations of a batch begin, after its data.
fn operations(words: &[u32]) -> usize {
    let [strips, alphas, paints, filters, gradients] = words[..5].try_into().unwrap();
    let strip = size_of::<vello_gpu::GpuStrip>() / 4;
    let bytes = |len: u32| (len as usize).div_ceil(4);
    5 + strips as usize * strip
        + bytes(alphas)
        + paints as usize
        + filters as usize
        + bytes(gradients)
}

#[test]
fn remote_player_survives_any_words() {
    let rounds = std::env::var("VELLO_REMOTE_ROUNDS").map_or(400, |n| n.parse().unwrap());
    let seed = std::env::var("VELLO_REMOTE_SEED").map_or(1, |n| n.parse().unwrap());
    let gpu = Gpu::new();
    let mut numbers = Numbers(seed);
    let (mut taken, mut refused) = (0, 0);
    let targets = gpu.targets(3);
    for round in 0..rounds {
        let (mut recorder, mut resources, mut player) = gpu.halves();
        let mut kinds = || [(); 3].map(|()| numbers.below(SCENES));
        let batches = [kinds(), kinds()].map(|kinds| record(&mut recorder, &mut resources, &kinds));
        let damaged = numbers.below(2);
        let scopes = [
            wgpu::ErrorFilter::Validation,
            wgpu::ErrorFilter::OutOfMemory,
            wgpu::ErrorFilter::Internal,
        ]
        .map(|filter| gpu.device.push_error_scope(filter));
        for (i, mut words) in batches.into_iter().enumerate() {
            if i == damaged {
                let operations = operations(&words);
                damage(&mut words, operations, &mut numbers);
            }
            match gpu.play(&mut player, &words, &targets) {
                Ok(()) => taken += 1,
                Err(_) => {
                    refused += 1;
                    break;
                }
            }
        }
        for scope in scopes.into_iter().rev() {
            let error = pollster::block_on(scope.pop());
            assert!(error.is_none(), "round {round}: {error:?}");
        }
        gpu.device.poll(wgpu::PollType::Poll).unwrap();
    }
    // Neither all of it noticed, nor nothing.
    assert!(taken > rounds / 10 && refused > rounds / 10);
}
