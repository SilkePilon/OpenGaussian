use gtk::{cairo, glib};
use gtk4 as gtk;

use gtk::prelude::*;
use gtk::subclass::prelude::*;

use crate::chart_data::{self, RingSeries};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Series {
    Psnr = 0,
    Ssim = 1,
    SplatCount = 2,
}

pub const SERIES_COUNT: usize = 3;

impl Series {
    pub fn label(self) -> &'static str {
        match self {
            Self::Psnr => "PSNR",
            Self::Ssim => "SSIM",
            Self::SplatCount => "Splats",
        }
    }

    pub fn color(self) -> (f64, f64, f64) {
        match self {
            Self::Psnr => (0.21, 0.52, 0.89),
            Self::Ssim => (0.35, 0.68, 0.42),
            Self::SplatCount => (0.96, 0.55, 0.14),
        }
    }

    pub fn format(self, value: f32) -> String {
        match self {
            Self::Psnr => format!("{value:.2} dB"),
            Self::Ssim => format!("{value:.3}"),
            Self::SplatCount => chart_data::format_count(value.max(0.0) as u32),
        }
    }

    pub fn format_axis(self, value: f32) -> String {
        match self {
            Self::Psnr => format!("{value:.0}"),
            Self::Ssim => format!("{value:.2}"),
            Self::SplatCount => chart_data::format_count(value.max(0.0) as u32),
        }
    }
}

const PAD: f64 = 10.0;
const LEGEND_HEIGHT: f64 = 20.0;
const AXIS_WIDTH: f64 = 46.0;
const AXIS_HEIGHT: f64 = 16.0;
const GRID_FRACTIONS: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

mod imp {
    use super::*;
    use glib::clone;
    use std::cell::RefCell;

    pub struct MetricsChart {
        pub(super) series: RefCell<[RingSeries; SERIES_COUNT]>,
        pub(super) shown: RefCell<Vec<Series>>,
        pub(super) placeholder: RefCell<String>,
    }

    impl Default for MetricsChart {
        fn default() -> Self {
            Self {
                series: RefCell::default(),
                shown: RefCell::new(vec![Series::Psnr, Series::Ssim, Series::SplatCount]),
                placeholder: RefCell::new("Waiting for the first samples…".to_owned()),
            }
        }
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
            obj.set_content_height(160);
            obj.set_hexpand(true);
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
            let shown = self.shown.borrow();
            let series = self.series.borrow();

            cr.set_source_rgba(fg.0, fg.1, fg.2, 0.05);
            cr.rectangle(0.0, 0.0, w, h);
            cr.fill()?;
            cr.set_font_size(11.0);

            let plot_x = PAD + AXIS_WIDTH;
            let plot_y = PAD + LEGEND_HEIGHT;
            let plot_w = (w - plot_x - PAD).max(1.0);
            let plot_h = (h - plot_y - PAD - AXIS_HEIGHT).max(1.0);
            let to_px = |(nx, ny): (f32, f32)| {
                (
                    plot_x + f64::from(nx) * plot_w,
                    plot_y + (1.0 - f64::from(ny)) * plot_h,
                )
            };

            let mut x = PAD;
            for &s in shown.iter() {
                let (r, g, b) = s.color();
                cr.set_source_rgb(r, g, b);
                cr.rectangle(x, PAD + 1.0, 9.0, 9.0);
                cr.fill()?;
                let text = match series[s as usize].last() {
                    Some((_, v)) => format!("{} {}", s.label(), s.format(v)),
                    None => s.label().to_owned(),
                };
                cr.set_source_rgba(fg.0, fg.1, fg.2, 0.85);
                cr.move_to(x + 13.0, PAD + 9.5);
                cr.show_text(&text)?;
                x += 13.0 + cr.text_extents(&text)?.width() + 18.0;
            }

            let refs: Vec<&RingSeries> = shown.iter().map(|&s| &series[s as usize]).collect();
            let Some((x_min, x_max)) = chart_data::x_domain(&refs) else {
                let text = self.placeholder.borrow();
                let ext = cr.text_extents(&text)?;
                cr.set_source_rgba(fg.0, fg.1, fg.2, 0.5);
                cr.move_to(plot_x + (plot_w - ext.width()) / 2.0, plot_y + plot_h / 2.0);
                cr.show_text(&text)?;
                return Ok(());
            };

            let primary = shown.first().copied();
            let primary_domain = primary
                .and_then(|s| chart_data::y_domain(&series[s as usize].points()))
                .filter(|(lo, hi)| hi > lo);

            cr.set_line_width(1.0);
            for frac in GRID_FRACTIONS {
                let y = plot_y + (1.0 - frac) * plot_h;
                cr.set_source_rgba(fg.0, fg.1, fg.2, 0.10);
                cr.move_to(plot_x, y.round() + 0.5);
                cr.line_to(plot_x + plot_w, y.round() + 0.5);
                cr.stroke()?;

                let (Some(s), Some((lo, hi))) = (primary, primary_domain) else {
                    continue;
                };
                if frac != 0.0 && frac != 0.5 && frac != 1.0 {
                    continue;
                }
                let text = s.format_axis(lo + (hi - lo) * frac as f32);
                let ext = cr.text_extents(&text)?;
                cr.set_source_rgba(fg.0, fg.1, fg.2, 0.45);
                cr.move_to(plot_x - 6.0 - ext.width(), y + 3.5);
                cr.show_text(&text)?;
            }

            for (text, tx) in [
                (format!("iter {x_min}"), plot_x),
                (format!("{x_max}"), plot_x + plot_w),
            ] {
                let ext = cr.text_extents(&text)?;
                let tx = if tx > plot_x { tx - ext.width() } else { tx };
                cr.set_source_rgba(fg.0, fg.1, fg.2, 0.45);
                cr.move_to(tx, plot_y + plot_h + AXIS_HEIGHT - 2.0);
                cr.show_text(&text)?;
            }

            cr.set_line_join(cairo::LineJoin::Round);
            cr.set_line_cap(cairo::LineCap::Round);

            for (idx, &s) in shown.iter().enumerate() {
                let points = series[s as usize].points();
                let norm = chart_data::normalize(&points, x_min, x_max);
                let Some(&newest) = norm.last() else {
                    continue;
                };
                let (r, g, b) = s.color();

                if norm.len() == 1 {
                    let (px, py) = to_px(newest);
                    cr.set_source_rgb(r, g, b);
                    cr.arc(px, py, 3.0, 0.0, std::f64::consts::TAU);
                    cr.fill()?;
                    continue;
                }

                let path = |cr: &cairo::Context| {
                    let (px, py) = to_px(norm[0]);
                    cr.move_to(px, py);
                    for &p in &norm[1..] {
                        let (px, py) = to_px(p);
                        cr.line_to(px, py);
                    }
                };

                if idx == 0 {
                    path(cr);
                    let (last_x, _) = to_px(newest);
                    let (first_x, _) = to_px(norm[0]);
                    cr.line_to(last_x, plot_y + plot_h);
                    cr.line_to(first_x, plot_y + plot_h);
                    cr.close_path();
                    cr.set_source_rgba(r, g, b, 0.12);
                    cr.fill()?;
                }

                cr.set_line_width(2.0);
                cr.set_source_rgb(r, g, b);
                path(cr);
                cr.stroke()?;

                let (px, py) = to_px(newest);
                cr.arc(px, py, 2.5, 0.0, std::f64::consts::TAU);
                cr.fill()?;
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

    pub fn set_series(&self, series: &[Series], placeholder: &str) {
        *self.imp().shown.borrow_mut() = series.to_vec();
        *self.imp().placeholder.borrow_mut() = placeholder.to_owned();
        self.queue_draw();
    }

    pub fn push(&self, series: Series, iter: u32, value: f32) {
        self.imp().series.borrow_mut()[series as usize].push(iter, value);
        self.queue_draw();
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_indices_stay_within_the_backing_array() {
        for s in [Series::Psnr, Series::Ssim, Series::SplatCount] {
            assert!((s as usize) < SERIES_COUNT);
        }
    }

    #[test]
    fn series_formats_match_their_units() {
        assert_eq!(Series::Psnr.format(28.456), "28.46 dB");
        assert_eq!(Series::Ssim.format(0.91234), "0.912");
        assert_eq!(Series::SplatCount.format(1_250_000.0), "1.2M");
        assert_eq!(Series::SplatCount.format(-5.0), "0");
    }

    #[test]
    fn axis_formats_are_shorter_than_legend_formats() {
        assert_eq!(Series::Psnr.format_axis(28.456), "28");
        assert_eq!(Series::Ssim.format_axis(0.91234), "0.91");
    }
}
