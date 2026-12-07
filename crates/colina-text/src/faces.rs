//! Faces admitted from bytes.
//!
//! A host loads a font the way it loads any project asset: it reads the bytes
//! and hands them in. The font system starts with an empty database and never
//! scans a system font directory, so shaping depends only on what the host
//! loaded — the same result on every machine and on wasm.

use cosmic_text::FontSystem;

use cosmic_text::fontdb;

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
    /// Primary family name; shaping selects the face by it.
    family: String,
    post_script_name: String,
}

impl Default for Faces {
    fn default() -> Self {
        Self::new()
    }
}

impl Faces {
    /// An empty font system: no system scan, a fixed locale, so shaping
    /// depends only on what `add_face` admitted.
    pub fn new() -> Self {
        Self {
            system: FontSystem::new_with_locale_and_db("en-US".to_owned(), fontdb::Database::new()),
            faces: Vec::new(),
        }
    }

    /// Admit one font file's bytes. The first readable face is the one the
    /// returned id names; bytes with no readable face are an error and leave
    /// the table unchanged (B4: corrupt data is red text, never a panic).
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
        let info = self
            .system
            .db()
            .face(id)
            .ok_or_else(|| "the font database lost the face it just loaded".to_owned())?;
        let Some((family, _)) = info.families.first() else {
            return Err("the font face declares no family name".to_owned());
        };
        let family = family.clone();
        let post_script_name = info.post_script_name.clone();
        if self.faces.iter().any(|face| face.id == id) {
            return Err("this font face is already loaded".to_owned());
        }
        self.faces.push(Face {
            id,
            family,
            post_script_name,
        });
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
}
