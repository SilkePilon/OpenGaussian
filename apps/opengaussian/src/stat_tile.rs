use gtk4 as gtk;

use gtk::prelude::*;

pub struct StatTile {
    pub root: gtk::Box,
    pub title: gtk::Label,
    pub value: gtk::Label,
    pub caption: gtk::Label,
}

impl Default for StatTile {
    fn default() -> Self {
        let root = gtk::Box::new(gtk::Orientation::Vertical, 2);
        root.add_css_class("card");
        root.add_css_class("stat-tile");
        let title = gtk::Label::new(None);
        title.add_css_class("caption-heading");
        title.add_css_class("dim-label");
        title.set_xalign(0.0);
        let value = gtk::Label::new(Some("—"));
        value.add_css_class("title-3");
        value.add_css_class("numeric");
        value.set_xalign(0.0);
        value.set_ellipsize(gtk::pango::EllipsizeMode::End);
        let caption = gtk::Label::new(None);
        caption.add_css_class("caption");
        caption.add_css_class("dim-label");
        caption.set_xalign(0.0);
        caption.set_ellipsize(gtk::pango::EllipsizeMode::End);
        root.append(&title);
        root.append(&value);
        root.append(&caption);
        Self {
            root,
            title,
            value,
            caption,
        }
    }
}

impl StatTile {
    pub fn install(&self, title: &str) {
        self.title.set_text(title);
    }

    pub fn set(&self, value: &str, caption: &str) {
        self.value.set_text(value);
        self.caption.set_text(caption);
    }

    pub fn reset(&self, value: &str) {
        self.set(value, "");
    }
}

pub fn tile_grid(tiles: &[&StatTile]) -> gtk::FlowBox {
    let grid = gtk::FlowBox::builder()
        .selection_mode(gtk::SelectionMode::None)
        .homogeneous(true)
        .min_children_per_line(2)
        .max_children_per_line(3)
        .row_spacing(8)
        .column_spacing(8)
        .build();
    for tile in tiles {
        grid.append(&tile.root);
    }
    grid
}

pub fn section(title: &str, child: &impl IsA<gtk::Widget>) -> gtk::Box {
    let label = gtk::Label::new(Some(title));
    label.add_css_class("heading");
    label.set_xalign(0.0);
    let boxed = gtk::Box::new(gtk::Orientation::Vertical, 8);
    boxed.append(&label);
    boxed.append(child);
    boxed
}
