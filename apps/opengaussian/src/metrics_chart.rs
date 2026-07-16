//! Live training-metrics chart: a `gtk::DrawingArea` subclass drawing two
//! min/max-normalized polylines (PSNR and splat count) over a shared
//! iteration axis via cairo, with a small legend and last-value labels.
//! The data model (ring buffers, normalization) lives in
//! [`crate::chart_data`] where it is unit-tested.

use gtk::{cairo, glib};
use gtk4 as gtk;

use gtk::prelude::*;
use gtk::subclass::prelude::*;

use crate::chart_data::{self, RingSeries};

/// A metric series drawn by [`MetricsChart`]. The discriminants index the
/// per-series storage, colors, and legend labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Series {
    Psnr = 0,
    SplatCount = 1,
}

const SERIES_COUNT: usize = 2;
/// Per-series line colors (RGB), indexed by `Series as usize`. Chosen to be
/// distinct from each other and legible on both light and dark backgrounds.
const COLORS: [(f64, f64, f64); SERIES_COUNT] = [(0.21, 0.52, 0.89), (0.96, 0.55, 0.14)];
/// Per-series legend labels, indexed by `Series as usize`.
const LABELS: [&str; SERIES_COUNT] = ["PSNR", "Splats"];
/// Padding around the plot area, in pixels.
const PAD: f64 = 8.0;
/// Height reserved above the plot for the legend row, in pixels.
const LEGEND_HEIGHT: f64 = 18.0;

mod imp {
    use super::*;
    use glib::clone;
    use std::cell::RefCell;

    #[derive(Default)]
    pub struct MetricsChart {
        /// Sample storage, indexed by `Series as usize`.
        pub(super) series: RefCell<[RingSeries; SERIES_COUNT]>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for MetricsChart {
        const NAME: &'static str = "OgMetricsChart";
        type Type = super::MetricsChart;
        type ParentType = gtk::DrawingArea;
    }

    impl ObjectImpl for MetricsChart {
        fn constructed(&self) {
            self.parent_constructed();
            let obj = self.obj();
            obj.set_content_height(100);
            obj.set_hexpand(true);
            obj.set_vexpand(true);
            obj.set_draw_func(clone!(
                #[weak]
                obj,
                move |_, cr, width, height| {
                    if let Err(e) = obj.imp().draw(cr, width, height) {
                        tracing::warn!("metrics chart draw failed: {e}");
                    }
                }
            ));
        }
    }

    impl WidgetImpl for MetricsChart {}
    impl DrawingAreaImpl for MetricsChart {}

    impl MetricsChart {
        pub(super) fn draw(
            &self,
            cr: &cairo::Context,
            width: i32,
            height: i32,
        ) -> Result<(), cairo::Error> {
            let obj = self.obj();
            let fg = obj.color();
            let fg = (
                f64::from(fg.red()),
                f64::from(fg.green()),
                f64::from(fg.blue()),
            );
            let (w, h) = (f64::from(width), f64::from(height));

            // Subtle plot background derived from the theme foreground, so
            // it works in both light and dark styles.
            cr.set_source_rgba(fg.0, fg.1, fg.2, 0.06);
            cr.rectangle(0.0, 0.0, w, h);
            cr.fill()?;

            cr.set_font_size(11.0);

            // Legend row (top-left): colored swatch + series name.
            let mut x = PAD;
            for (idx, label) in LABELS.iter().enumerate() {
                let (r, g, b) = COLORS[idx];
                cr.set_source_rgb(r, g, b);
                cr.rectangle(x, PAD, 10.0, 10.0);
                cr.fill()?;
                cr.set_source_rgba(fg.0, fg.1, fg.2, 0.8);
                cr.move_to(x + 14.0, PAD + 9.5);
                cr.show_text(label)?;
                x += 14.0 + cr.text_extents(label)?.width() + 16.0;
            }

            // Plot area below the legend.
            let plot_x = PAD;
            let plot_y = PAD + LEGEND_HEIGHT;
            let plot_w = (w - 2.0 * PAD).max(1.0);
            let plot_h = (h - plot_y - PAD).max(1.0);
            let to_px = |(nx, ny): (f32, f32)| {
                (
                    plot_x + f64::from(nx) * plot_w,
                    plot_y + (1.0 - f64::from(ny)) * plot_h,
                )
            };

            let series = self.series.borrow();
            let refs: Vec<&RingSeries> = series.iter().collect();
            let Some((x_min, x_max)) = chart_data::x_domain(&refs) else {
                // No samples yet: a dim hint instead of an empty rectangle.
                let text = "Metrics appear once training runs";
                let ext = cr.text_extents(text)?;
                cr.set_source_rgba(fg.0, fg.1, fg.2, 0.5);
                cr.move_to(plot_x + (plot_w - ext.width()) / 2.0, plot_y + plot_h / 2.0);
                cr.show_text(text)?;
                return Ok(());
            };

            cr.set_line_width(2.0);
            cr.set_line_join(cairo::LineJoin::Round);
            cr.set_line_cap(cairo::LineCap::Round);

            for (idx, ring) in series.iter().enumerate() {
                let points = ring.points();
                let norm = chart_data::normalize(&points, x_min, x_max);
                let Some(&newest) = norm.last() else {
                    continue;
                };
                let (r, g, b) = COLORS[idx];
                cr.set_source_rgb(r, g, b);

                if norm.len() == 1 {
                    // A single sample has no line to draw; mark it instead.
                    let (px, py) = to_px(newest);
                    cr.arc(px, py, 3.0, 0.0, std::f64::consts::TAU);
                    cr.fill()?;
                } else {
                    let (px, py) = to_px(norm[0]);
                    cr.move_to(px, py);
                    for &p in &norm[1..] {
                        let (px, py) = to_px(p);
                        cr.line_to(px, py);
                    }
                    cr.stroke()?;
                }

                // Last-value label, right-aligned at the newest point's height.
                if let Some((_, value)) = ring.last() {
                    let text = if idx == Series::Psnr as usize {
                        format!("{value:.1}")
                    } else {
                        chart_data::format_count(value.max(0.0) as u32)
                    };
                    let ext = cr.text_extents(&text)?;
                    let (_, py) = to_px(newest);
                    let ty = (py - 4.0).clamp(plot_y + ext.height(), plot_y + plot_h);
                    cr.move_to(plot_x + plot_w - ext.width() - 2.0, ty);
                    cr.show_text(&text)?;
                }
            }
            Ok(())
        }
    }
}

glib::wrapper! {
    pub struct MetricsChart(ObjectSubclass<imp::MetricsChart>)
        @extends gtk::DrawingArea, gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl MetricsChart {
    pub fn new() -> Self {
        glib::Object::new()
    }

    /// Append one sample to `series` and redraw.
    pub fn push(&self, series: Series, iter: u32, value: f32) {
        self.imp().series.borrow_mut()[series as usize].push(iter, value);
        self.queue_draw();
    }

    /// Drop all samples from every series and redraw.
    pub fn clear(&self) {
        for s in self.imp().series.borrow_mut().iter_mut() {
            s.clear();
        }
        self.queue_draw();
    }
}

impl Default for MetricsChart {
    fn default() -> Self {
        Self::new()
    }
}
