//! Faces admitted from bytes.
//!
//! A host loads a font the way it loads any project asset: it reads the bytes
//! and hands them in. The font system starts with an empty database and never
//! scans a system font directory, so shaping depends only on what the host
//! loaded — the same result on every machine and on wasm.

use cosmic_text::FontSystem;

use cosmic_text::fontdb;

/// Family of the face compiled into the crate. Rich labels set their inline
/// icons in it, so it is loaded with every [`Faces`] but never named by a
/// [`FaceId`].
pub(crate) const PLACEHOLDER_FAMILY: &str = "colina-placeholder";

/// The sixteen blank glyphs (U+E000..U+E00F) inline icons are shaped with:
/// every glyph is 1 em wide, empty, and 0.8 em above the baseline with 0.2 em
/// below it.
const PLACEHOLDER_FONT: &[u8] = include_bytes!("../../../assets/fonts/colina-placeholder.ttf");

/// Largest glyph extent admission accepts, in ems: a corrupted outline beyond
/// this overflows the rasterizer's fixed-point arithmetic.
const MAX_EXTENT_EM: i32 = 8;

/// One face the host loaded, by position (the number the host passes back).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FaceId(u32);

impl FaceId {
    /// The number a host passes back. An index never handed out resolves to
    /// no face, which `layout_line` reports as an error.
    pub fn from_index(index: u32) -> Self {
        Self(index)
    }

    pub fn index(self) -> u32 {
        self.0
    }
}

/// The admitted faces and the shaping state that goes with them.
pub struct Faces {
    system: FontSystem,
    faces: Vec<Face>,
}

struct Face {
    id: fontdb::ID,
    /// Primary family name; shaping selects the face by it and by the three
    /// attributes below, so faces of one family stay apart.
    family: String,
    post_script_name: String,
    weight: fontdb::Weight,
    style: fontdb::Style,
    stretch: fontdb::Stretch,
}

impl Face {
    /// The face as the table keeps it, or `None` when the font declares no
    /// family and shaping could never select it.
    fn from_info(info: &fontdb::FaceInfo) -> Option<Self> {
        let (family, _) = info.families.first()?;
        Some(Self {
            id: info.id,
            family: family.clone(),
            post_script_name: info.post_script_name.clone(),
            weight: info.weight,
            style: info.style,
            stretch: info.stretch,
        })
    }

    /// Whether shaping attributes cannot tell this face from `other`.
    fn same_selection(&self, other: &Self) -> bool {
        self.family == other.family
            && self.weight == other.weight
            && self.style == other.style
            && self.stretch == other.stretch
    }
}

impl Default for Faces {
    fn default() -> Self {
        Self::new()
    }
}

impl Faces {
    /// An empty font system: no system scan, a fixed locale, so shaping
    /// depends only on what `add_face` admitted. The compiled-in placeholder
    /// face is loaded as well: it is the only face in the database that no
    /// `FaceId` names, so a host cannot select it as label text.
    pub fn new() -> Self {
        let mut system =
            FontSystem::new_with_locale_and_db("en-US".to_owned(), fontdb::Database::new());
        system.db_mut().load_font_data(PLACEHOLDER_FONT.to_vec());
        Self {
            system,
            faces: Vec::new(),
        }
    }

    /// Admit one font file's bytes. The first readable face is the one the
    /// returned id names (the later faces of a collection are dropped); bytes
    /// with no readable face, or damage known to panic the text stack (an
    /// unsorted table directory, missing horizontal metrics, a glyph record
    /// shaped like the one that trips the outline reader) are an error and
    /// leave the table unchanged (fail-soft: corrupt data is red text,
    /// never a panic).
    pub fn add_face(&mut self, bytes: &[u8]) -> Result<FaceId, String> {
        if bytes.is_empty() {
            return Err("font data is empty".to_owned());
        }
        let ids = self
            .system
            .db_mut()
            .load_font_source(fontdb::Source::Binary(std::sync::Arc::new(bytes.to_vec())));
        let Some(id) = ids.first().copied() else {
            return Err("font data contains no readable face".to_owned());
        };
        // One `FaceId` names one database face: drop the rest of a collection.
        for extra in ids.iter().skip(1).copied() {
            self.system.db_mut().remove_face(extra);
        }
        // fontdb parses only the table directory, names and OS/2/post, so a
        // corrupt outline table reaches the shaper; validate the face now and
        // roll it back when the bytes cannot be shaped safely.
        if let Err(reason) = validate_face(self.system.db(), id) {
            self.system.db_mut().remove_face(id);
            return Err(reason);
        }
        let Some(info) = self.system.db().face(id) else {
            self.system.db_mut().remove_face(id);
            return Err("the font database lost the face it just loaded".to_owned());
        };
        let Some(face) = Face::from_info(info) else {
            self.system.db_mut().remove_face(id);
            return Err("the font face declares no family name".to_owned());
        };
        if self.faces.iter().any(|loaded| loaded.same_selection(&face)) {
            self.system.db_mut().remove_face(id);
            return Err("this font face is already loaded".to_owned());
        }
        self.faces.push(face);
        Ok(FaceId(self.faces.len() as u32 - 1))
    }

    pub fn len(&self) -> usize {
        self.faces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.faces.is_empty()
    }

    /// The face behind an id, or `None` for an index never handed out.
    pub fn face(&self, face: FaceId) -> Option<FaceRef<'_>> {
        self.faces.get(face.0 as usize).map(|face| FaceRef {
            font_id: face.id,
            family: &face.family,
            post_script_name: &face.post_script_name,
            weight: face.weight,
            style: face.style,
            stretch: face.stretch,
        })
    }

    /// Family name of a face (shaping attributes select by family).
    pub fn family(&self, face: FaceId) -> Option<&str> {
        self.face(face).map(|face| face.family)
    }

    /// PostScript name of a face: a stable label for reports and tests.
    pub fn post_script_name(&self, face: FaceId) -> Option<&str> {
        self.face(face).map(|face| face.post_script_name)
    }

    /// Whether the compiled-in placeholder face is in the font database. A
    /// rich label with icon spans needs it; without it the shaper would turn
    /// every icon into a missing glyph.
    pub(crate) fn has_placeholder(&self) -> bool {
        self.system.db().faces().any(|face| {
            face.families
                .iter()
                .any(|(family, _)| family == PLACEHOLDER_FAMILY)
        })
    }

    pub(crate) fn system_mut(&mut self) -> &mut FontSystem {
        &mut self.system
    }
}

/// One admitted face as the rest of the crate sees it.
#[derive(Clone, Copy, Debug)]
pub struct FaceRef<'a> {
    pub font_id: fontdb::ID,
    pub family: &'a str,
    pub post_script_name: &'a str,
    pub weight: fontdb::Weight,
    pub style: fontdb::Style,
    pub stretch: fontdb::Stretch,
}

/// Parse the face the way the text stack will read it and refuse the damage
/// known to panic there. Nothing else is refused: real fonts carry plenty of
/// harmless quirks, and the stack skips a glyph it cannot read.
fn validate_face(db: &fontdb::Database, id: fontdb::ID) -> Result<(), String> {
    db.with_face_data(id, |data, index| {
        let face = ttf_parser::Face::parse(data, index)
            .map_err(|_| "font data has no valid OpenType face".to_owned())?;
        check_tables(&face)?;
        check_glyph_records(&face)?;
        check_glyph_extents(&face)
    })
    .unwrap_or_else(|| Err("the font database lost the face it just loaded".to_owned()))
}

/// The stack's metric reader finds its tables by binary search and takes its
/// metric count from `hhea`; so does this parser, with a different pivot. A
/// directory that is not sorted by tag hides tables from one reader while the
/// other still finds them, and a missing `hhea` leaves a metric count of zero
/// that the reader subtracts from.
fn check_tables(face: &ttf_parser::Face<'_>) -> Result<(), String> {
    let records = &face.raw_face().table_records;
    let unsorted = (1..records.len()).find_map(|index| {
        let (previous, current) = (records.get(index - 1)?, records.get(index)?);
        (previous.tag >= current.tag).then_some(index)
    });
    if let Some(index) = unsorted {
        return Err(format!("table directory entry {index} is out of tag order"));
    }
    if face.tables().hmtx.is_none() || face.tables().hhea.number_of_metrics == 0 {
        return Err("the font declares no horizontal metrics".to_owned());
    }
    Ok(())
}

/// The outline reader (read-fonts 0.41) treats a glyph that declares zero
/// contours like a simple one and indexes its point list for it, so a record
/// of that shape with data behind its header panics it. Every other
/// unreadable record the stack skips, which makes this the only glyph damage
/// refused here.
fn check_glyph_records(face: &ttf_parser::Face<'_>) -> Result<(), String> {
    let raw = face.raw_face();
    let (Some(glyf), Some(loca)) = (
        raw.table(ttf_parser::Tag::from_bytes(b"glyf")),
        raw.table(ttf_parser::Tag::from_bytes(b"loca")),
    ) else {
        return Ok(());
    };
    let long_format = matches!(
        face.tables().head.index_to_location_format,
        ttf_parser::head::IndexToLocationFormat::Long
    );
    let offset = |index: usize| -> Option<usize> {
        if long_format {
            let at = index * 4;
            let bytes = loca.get(at..at + 4)?.try_into().ok()?;
            Some(u32::from_be_bytes(bytes) as usize)
        } else {
            let at = index * 2;
            let bytes = loca.get(at..at + 2)?.try_into().ok()?;
            Some(usize::from(u16::from_be_bytes(bytes)) * 2)
        }
    };
    for glyph in 0..usize::from(face.number_of_glyphs()) {
        let (Some(start), Some(end)) = (offset(glyph), offset(glyph + 1)) else {
            continue;
        };
        let Some(record) = glyf.get(start..end) else {
            continue;
        };
        // The ten-byte glyph header, then the instruction length.
        let (Some(contours), Some(instructions)) = (record.get(..2), record.get(10..12)) else {
            continue;
        };
        let instructions = usize::from(u16::from_be_bytes([instructions[0], instructions[1]]));
        if contours == [0, 0] && record.len() > 12 + instructions {
            return Err(format!(
                "font glyph {glyph} declares no contours but carries data"
            ));
        }
    }
    Ok(())
}

/// A glyph's outline must fit in [`MAX_EXTENT_EM`] ems. The rasterizer
/// computes in fixed point, so a corrupted outline with absurd coordinates
/// overflows its arithmetic instead of drawing nothing; real fonts stay well
/// under 4 ems (symbol and display faces included).
fn check_glyph_extents(face: &ttf_parser::Face<'_>) -> Result<(), String> {
    let limit = i32::from(face.units_per_em()) * MAX_EXTENT_EM;
    for glyph in 0..face.number_of_glyphs() {
        let Some(bbox) = face.glyph_bounding_box(ttf_parser::GlyphId(glyph)) else {
            continue;
        };
        let extent = i32::from(bbox.x_min)
            .abs()
            .max(i32::from(bbox.x_max).abs())
            .max(i32::from(bbox.y_min).abs())
            .max(i32::from(bbox.y_max).abs());
        if extent > limit {
            return Err(format!(
                "font glyph {glyph} spans more than {MAX_EXTENT_EM} ems"
            ));
        }
    }
    Ok(())
}
