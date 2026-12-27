//! SQLite WAL catalog database storing both indexed photo metadata (sourced from
//! `.rawr.json` + `.xmp` sidecars and EXIF headers) and durable user organization state
//! (albums, smart collections, named people tags, photo stacks, and publish-service state).
//!
//! IMPORTANT: While per-photo develop recipes and basic curation live in sidecars next to the
//! RAW files, album memberships, people associations, smart collections, stacks, and publish
//! tracking are stored **only** in this SQLite database — treat it as durable user data and
//! never prune or delete it on incomplete scans.

mod collections;
mod photos;
mod publish;
mod queries;
mod schema;
mod types;

#[cfg(test)]
mod tests;

pub use publish::{
    PublishItemRecord, PublishItemStatus, PublishServiceRecord, compute_publish_render_hash,
    compute_recipe_hash, evaluate_publish_item_status, evaluate_publish_item_status_cancellable,
};
pub(crate) use queries::normalize_path_key;
pub(crate) use types::CachedFolderExif;
pub use types::{
    Album, CatalogEntry, CatalogFilter, CatalogScope, DbError, ExifFacets, PersonRecord,
    SmartCollection, SmartCollectionRule, SortField,
};

use rusqlite::Connection;
use std::path::Path;
use std::time::Duration;

pub struct CatalogDb {
    conn: Connection,
}

impl CatalogDb {
    pub fn open(db_path: &Path) -> Result<Self, DbError> {
        if let Some(parent) = db_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let conn = Connection::open(db_path)?;
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "temp_store", "MEMORY")?;
        schema::init_schema(&conn)?;
        Ok(Self { conn })
    }

    pub fn open_in_memory() -> Result<Self, DbError> {
        let conn = Connection::open_in_memory()?;
        schema::init_schema(&conn)?;
        Ok(Self { conn })
    }
}
