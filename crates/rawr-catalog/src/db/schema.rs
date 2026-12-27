//! SQLite catalog schema initialization, graceful legacy column migrations, and indexes.

use super::DbError;
use rusqlite::Connection;

pub(super) fn init_schema(conn: &Connection) -> Result<(), DbError> {
    conn.execute_batch(
        "
            CREATE TABLE IF NOT EXISTS photos (
                path          TEXT PRIMARY KEY,
                folder        TEXT NOT NULL,
                file_name     TEXT NOT NULL,
                file_size     INTEGER NOT NULL,
                mtime_unix    INTEGER NOT NULL,
                rating        INTEGER NOT NULL DEFAULT 0,
                flag          INTEGER NOT NULL DEFAULT 0,
                color_label   INTEGER NOT NULL DEFAULT 0,
                is_edited     INTEGER NOT NULL DEFAULT 0,
                camera_model  TEXT,
                lens          TEXT,
                iso           INTEGER,
                aperture      REAL,
                focal_mm      REAL,
                shutter       TEXT,
                capture_date  TEXT,
                keywords      TEXT NOT NULL DEFAULT '',
                title                  TEXT,
                caption                TEXT,
                creator                TEXT,
                copyright              TEXT,
                in_quick_collection    INTEGER NOT NULL DEFAULT 0,
                stack_id               INTEGER,
                stack_rank             INTEGER NOT NULL DEFAULT 0,
                gps_lat                REAL,
                gps_lon                REAL,
                capture_timestamp_unix INTEGER,
                is_video               INTEGER NOT NULL DEFAULT 0,
                has_smart_preview      INTEGER NOT NULL DEFAULT 0,
                mtime_ns               INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_photos_folder ON photos(folder);
            CREATE INDEX IF NOT EXISTS idx_photos_rating ON photos(rating);
            CREATE INDEX IF NOT EXISTS idx_photos_flag   ON photos(flag);

            CREATE TABLE IF NOT EXISTS collections (
                id   INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS collection_items (
                collection_id INTEGER NOT NULL,
                photo_path    TEXT NOT NULL,
                PRIMARY KEY (collection_id, photo_path)
            );
            CREATE INDEX IF NOT EXISTS idx_collection_items_path ON collection_items(photo_path);

            CREATE TABLE IF NOT EXISTS smart_collections (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                name      TEXT NOT NULL UNIQUE,
                rule_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS people (
                id   INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS photo_people (
                person_id  INTEGER NOT NULL,
                photo_path TEXT NOT NULL,
                PRIMARY KEY (person_id, photo_path)
            );
            CREATE INDEX IF NOT EXISTS idx_photo_people_path ON photo_people(photo_path);

            CREATE TABLE IF NOT EXISTS catalog_meta (
                key   TEXT PRIMARY KEY,
                value INTEGER NOT NULL
            );
            INSERT OR IGNORE INTO catalog_meta (key, value) VALUES ('photos_write_gen', 1);
            INSERT OR IGNORE INTO catalog_meta (key, value) VALUES ('publish_item_gen', 1);

            CREATE TABLE IF NOT EXISTS publish_services (
                id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                name                 TEXT NOT NULL UNIQUE,
                target_dir           TEXT NOT NULL,
                export_settings_json TEXT NOT NULL DEFAULT '{}',
                created_unix         INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS publish_items (
                service_id            INTEGER NOT NULL,
                photo_path            TEXT NOT NULL,
                published_mtime       INTEGER NOT NULL DEFAULT 0,
                published_recipe_hash TEXT NOT NULL DEFAULT '',
                published_output_path TEXT,
                output_sha256 BLOB,
                item_generation       INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (service_id, photo_path)
            );
            CREATE INDEX IF NOT EXISTS idx_publish_items_path ON publish_items(photo_path);
            ",
    )?;

    // Graceful schema migration for existing SQLite databases created prior to these columns.
    for alter in [
        "ALTER TABLE photos ADD COLUMN capture_date TEXT",
        "ALTER TABLE photos ADD COLUMN keywords TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE photos ADD COLUMN title TEXT",
        "ALTER TABLE photos ADD COLUMN caption TEXT",
        "ALTER TABLE photos ADD COLUMN creator TEXT",
        "ALTER TABLE photos ADD COLUMN copyright TEXT",
        "ALTER TABLE photos ADD COLUMN in_quick_collection INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE photos ADD COLUMN stack_id INTEGER",
        "ALTER TABLE photos ADD COLUMN stack_rank INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE photos ADD COLUMN gps_lat REAL",
        "ALTER TABLE photos ADD COLUMN gps_lon REAL",
        "ALTER TABLE photos ADD COLUMN capture_timestamp_unix INTEGER",
        "ALTER TABLE photos ADD COLUMN is_video INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE photos ADD COLUMN has_smart_preview INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE photos ADD COLUMN mtime_ns INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE publish_items ADD COLUMN output_sha256 BLOB",
        "ALTER TABLE publish_items ADD COLUMN item_generation INTEGER NOT NULL DEFAULT 1",
    ] {
        if let Err(err) = conn.execute(alter, []) {
            let msg = err.to_string().to_ascii_lowercase();
            if !msg.contains("duplicate column") {
                return Err(DbError::Sql(err));
            }
        }
    }

    conn.execute_batch(
        "
            CREATE INDEX IF NOT EXISTS idx_photos_capture_date     ON photos(capture_date);
            CREATE INDEX IF NOT EXISTS idx_photos_stack_id         ON photos(stack_id);
            CREATE INDEX IF NOT EXISTS idx_photos_quick_collection ON photos(in_quick_collection);
            CREATE INDEX IF NOT EXISTS idx_photos_is_edited        ON photos(is_edited);
            CREATE INDEX IF NOT EXISTS idx_photos_iso              ON photos(iso);
            CREATE INDEX IF NOT EXISTS idx_photos_camera_model     ON photos(camera_model);
            CREATE INDEX IF NOT EXISTS idx_photos_lens             ON photos(lens);
            CREATE INDEX IF NOT EXISTS idx_photos_color_label      ON photos(color_label);
            CREATE INDEX IF NOT EXISTS idx_photos_mtime_unix       ON photos(mtime_unix);
            ",
    )?;

    Ok(())
}
