// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for initializing the output target.

use crate::renderer::{Layer, Renderer};
use vello_common::color::AlphaColor;
use vello_common::color::palette::css::{BLUE, LIME, ORANGE};
use vello_common::draw::FillDraw;
use vello_common::kurbo::{Affine, Rect, Shape};
use vello_common::paint::PaintRef;
use vello_common::peniko::{BlendMode, Compose, Mix};
use vello_dev_macros::vello_test;
use vello_gpu::{ClearSettings, RectU16, TargetInit};

const CLEAR_RECTS: &[RectU16] = &[
    RectU16::new(6, 6, 32, 32),
    RectU16::new(56, 10, 90, 44),
    RectU16::new(22, 58, 66, 92),
];
const EMPTY_CLEAR_RECTS: &[RectU16] = &[
    RectU16::new(100, 100, u16::MAX, u16::MAX),
    RectU16::new(24, 24, 12, 12),
];

fn prepare_clear_test(ctx: &mut impl Renderer) {
    ctx.flush();
    ctx.render();
    ctx.reset();
}

fn draw_destructive_root_blend(ctx: &mut impl Renderer) {
    ctx.fill(FillDraw::new(Rect::new(8.0, 24.0, 92.0, 76.0), LIME));

    let rect = Rect::new(36.0, 36.0, 64.0, 64.0);
    let clip = rect.to_path(0.1);
    ctx.push_layer(
        Layer::default()
            .with_clip(&clip)
            .with_blend_mode(BlendMode::new(Mix::Normal, Compose::Clear)),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(rect, LIME));
    ctx.pop_layer();
}

/// Draws that blend by themselves, each partly over the one before and partly over the target.
/// No two add up to more than all: how much of the sum an edge then has isn't the same everywhere.
fn draw_blended_on_root(ctx: &mut impl Renderer) {
    for (index, (mix, compose)) in [
        (Mix::Normal, Compose::Plus),
        (Mix::Normal, Compose::DestOver),
        (Mix::Normal, Compose::DestOut),
        (Mix::Normal, Compose::SrcAtop),
        (Mix::Normal, Compose::Xor),
        (Mix::Screen, Compose::SrcOver),
        (Mix::Multiply, Compose::SrcOver),
        (Mix::Exclusion, Compose::SrcOver),
    ]
    .into_iter()
    .enumerate()
    {
        let x = 2.0 + (index % 4) as f64 * 24.0;
        let y = 10.0 + (index / 4) as f64 * 44.0;
        ctx.fill(FillDraw::new(
            Rect::new(x, y, x + 14.0, y + 24.0),
            LIME.with_alpha(0.5),
        ));
        let blended =
            PaintRef::from(ORANGE.with_alpha(0.4)).with_blend_mode(BlendMode::new(mix, compose));
        ctx.fill(FillDraw::new(
            Rect::new(x + 6.5, y + 8.5, x + 21.5, y + 32.5),
            blended,
        ));
    }
}

#[vello_test]
fn clear_area_viewport_uses_requested_color(ctx: &mut impl Renderer) {
    prepare_clear_test(ctx);
    ctx.set_target_init(TargetInit::Clear(ClearSettings::Viewport {
        color: AlphaColor::from_rgba8(18, 52, 86, 120),
    }));
    ctx.fill(FillDraw::new(Rect::new(16.0, 16.0, 48.0, 48.0), LIME));
}

#[vello_test]
fn clear_area_viewport_is_preserved_under_src_over(ctx: &mut impl Renderer) {
    prepare_clear_test(ctx);
    ctx.set_target_init(TargetInit::Clear(ClearSettings::Viewport { color: BLUE }));
    ctx.fill(FillDraw::new(
        Rect::new(16.0, 16.0, 48.0, 48.0),
        LIME.with_alpha(0.5),
    ));
}

#[vello_test]
fn clear_area_viewport_clears_without_drawing(ctx: &mut impl Renderer) {
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 100.0, 100.0), BLUE));
    prepare_clear_test(ctx);

    ctx.set_target_init(TargetInit::Clear(ClearSettings::Viewport { color: LIME }));
}

#[vello_test]
fn clear_background_isolates_root_blend(ctx: &mut impl Renderer) {
    prepare_clear_test(ctx);
    ctx.set_target_init(TargetInit::Clear(ClearSettings::Viewport { color: BLUE }));
    draw_destructive_root_blend(ctx);
}

#[vello_test]
fn clear_background_isolates_blended_draws(ctx: &mut impl Renderer) {
    prepare_clear_test(ctx);
    ctx.set_target_init(TargetInit::Clear(ClearSettings::Viewport { color: BLUE }));
    draw_blended_on_root(ctx);
}

#[vello_test(skip_webgl)]
fn src_over_isolates_blended_draws(ctx: &mut impl Renderer) {
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 100.0, 100.0), BLUE));
    prepare_clear_test(ctx);

    ctx.set_target_init(TargetInit::SrcOver);
    draw_blended_on_root(ctx);
}

#[vello_test(skip_webgl)]
fn src_over_isolates_root_blend(ctx: &mut impl Renderer) {
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 100.0, 100.0), BLUE));
    prepare_clear_test(ctx);

    ctx.set_target_init(TargetInit::SrcOver);
    draw_destructive_root_blend(ctx);
}

#[vello_test(skip_webgl)]
fn clear_area_rects_use_requested_color(ctx: &mut impl Renderer) {
    prepare_clear_test(ctx);
    ctx.set_target_init(TargetInit::Clear(ClearSettings::Rects {
        color: AlphaColor::from_rgba8(18, 52, 86, 120),
        rects: CLEAR_RECTS,
    }));
    ctx.fill(FillDraw::new(Rect::new(8.0, 8.0, 24.0, 24.0), LIME));
}

#[vello_test(skip_webgl)]
fn clear_area_rects_clear_to_transparent(ctx: &mut impl Renderer) {
    prepare_clear_test(ctx);
    ctx.set_target_init(TargetInit::Clear(ClearSettings::Rects {
        color: AlphaColor::TRANSPARENT,
        rects: CLEAR_RECTS,
    }));
}

#[vello_test(skip_webgl)]
fn clear_area_rects_clear_to_translucent_color(ctx: &mut impl Renderer) {
    prepare_clear_test(ctx);
    ctx.set_target_init(TargetInit::Clear(ClearSettings::Rects {
        color: BLUE.with_alpha(0.1),
        rects: CLEAR_RECTS,
    }));
}

#[vello_test(skip_webgl)]
fn clear_area_empty_rects_preserve_existing_pixels(ctx: &mut impl Renderer) {
    prepare_clear_test(ctx);
    ctx.set_target_init(TargetInit::Clear(ClearSettings::Rects {
        color: AlphaColor::from_rgba8(18, 52, 86, 120),
        rects: EMPTY_CLEAR_RECTS,
    }));
    ctx.fill(FillDraw::new(Rect::new(16.0, 16.0, 48.0, 48.0), LIME));
}

#[vello_test(skip_webgl)]
fn clear_disabled_preserves_existing_pixels(ctx: &mut impl Renderer) {
    prepare_clear_test(ctx);
    ctx.set_target_init(TargetInit::SrcOver);
}
