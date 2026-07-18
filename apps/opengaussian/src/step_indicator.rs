//! Compact step indicator: one pill per pipeline stage (icon + name),
//! shown as a second top bar on every wizard page. The pill for the page's
//! own stage is accent-tinted ("current"), completed stages show a
//! checkmark, and pending stages are dimmed. Purely informational — the
//! flow stays linear with Back, so pills are not clickable.

use gtk::glib;
use gtk4 as gtk;
use libadwaita as adw;

use adw::prelude::*;
use adw::subclass::prelude::*;
use og_core::pipeline::Stage;
use std::cell::RefCell;

/// The symbolic icon representing `stage` while it is not yet done.
fn stage_icon(stage: Stage) -> &'static str {
    match stage {
        Stage::Import => "folder-pictures-symbolic",
        Stage::Poses => "camera-photo-symbolic",
        Stage::Train => "applications-science-symbolic",
        Stage::Export => "document-save-symbolic",
    }
}

/// One pill's widgets, kept for state updates.
pub struct Item {
    pill: gtk::Box,
    icon: gtk::Image,
    stage: Stage,
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct StepIndicator {
        pub items: RefCell<Vec<Item>>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for StepIndicator {
        const NAME: &'static str = "OgStepIndicator";
        type Type = super::StepIndicator;
        type ParentType = adw::Bin;
    }

    impl ObjectImpl for StepIndicator {
        fn constructed(&self) {
            self.parent_constructed();
            let obj = self.obj();

            let hbox = gtk::Box::new(gtk::Orientation::Horizontal, 4);
            hbox.set_halign(gtk::Align::Center);
            hbox.set_margin_top(2);
            hbox.set_margin_bottom(8);

            let mut items = Vec::new();
            for stage in Stage::all() {
                let icon = gtk::Image::from_icon_name(stage_icon(stage));
                let label = gtk::Label::new(Some(&stage.to_string()));
                label.add_css_class("caption");

                let pill = gtk::Box::new(gtk::Orientation::Horizontal, 6);
                pill.add_css_class("step-item");
                pill.append(&icon);
                pill.append(&label);
                hbox.append(&pill);
                items.push(Item { pill, icon, stage });
            }
            *self.items.borrow_mut() = items;
            obj.set_child(Some(&hbox));
        }
    }

    impl WidgetImpl for StepIndicator {}
    impl BinImpl for StepIndicator {}
}

glib::wrapper! {
    pub struct StepIndicator(ObjectSubclass<imp::StepIndicator>)
        @extends adw::Bin, gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl StepIndicator {
    /// An indicator whose "current" pill is `current` (the page's stage).
    pub fn new(current: Stage) -> Self {
        let this: Self = glib::Object::new();
        for item in this.imp().items.borrow().iter() {
            if item.stage == current {
                item.pill.add_css_class("current");
            }
        }
        this
    }

    /// Mark one stage's pill done (checkmark, success tint) or not.
    pub fn set_done(&self, stage: Stage, done: bool) {
        for item in self.imp().items.borrow().iter() {
            if item.stage != stage {
                continue;
            }
            if done {
                item.pill.add_css_class("done");
                item.icon.set_icon_name(Some("object-select-symbolic"));
            } else {
                item.pill.remove_css_class("done");
                item.icon.set_icon_name(Some(stage_icon(stage)));
            }
        }
    }
}
