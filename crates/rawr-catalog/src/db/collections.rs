//! Durable user organization CRUD: Albums, People tagging, Smart Collections, and Photo Stacks.

use super::queries::push_smart_rule_clauses;
use super::{Album, CatalogDb, DbError, PersonRecord, SmartCollection, SmartCollectionRule};
use rusqlite::{OptionalExtension, params, params_from_iter};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

impl CatalogDb {
    // ── Albums (Collections) CRUD ────────────────────────────────────────────

    pub fn list_albums(&self) -> Result<Vec<Album>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT c.id, c.name, COUNT(p.path)
             FROM collections c
             LEFT JOIN collection_items ci ON ci.collection_id = c.id
             LEFT JOIN photos p ON p.path = ci.photo_path
             GROUP BY c.id, c.name
             ORDER BY c.name COLLATE NOCASE ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(Album {
                id: row.get(0)?,
                name: row.get(1)?,
                photo_count: row.get::<_, i64>(2)?.max(0) as usize,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    pub fn create_album(&self, name: &str) -> Result<i64, DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Album name cannot be empty".to_owned(),
            ));
        }
        self.conn.execute(
            "INSERT INTO collections (name) VALUES (?1)",
            params![trimmed],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn rename_album(&self, album_id: i64, new_name: &str) -> Result<(), DbError> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Album name cannot be empty".to_owned(),
            ));
        }
        self.conn.execute(
            "UPDATE collections SET name = ?1 WHERE id = ?2",
            params![trimmed, album_id],
        )?;
        Ok(())
    }

    pub fn delete_album(&self, album_id: i64) -> Result<(), DbError> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "DELETE FROM collection_items WHERE collection_id = ?1",
            params![album_id],
        )?;
        tx.execute("DELETE FROM collections WHERE id = ?1", params![album_id])?;
        tx.commit()?;
        Ok(())
    }

    pub fn add_photos_to_album(&self, album_id: i64, paths: &[PathBuf]) -> Result<usize, DbError> {
        let tx = self.conn.unchecked_transaction()?;
        let mut added = 0usize;
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO collection_items (collection_id, photo_path) VALUES (?1, ?2)",
            )?;
            for path in paths {
                added += stmt.execute(params![album_id, path.to_string_lossy().as_ref()])?;
            }
        }
        tx.commit()?;
        Ok(added)
    }

    pub fn remove_photos_from_album(
        &self,
        album_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        let tx = self.conn.unchecked_transaction()?;
        let mut removed = 0usize;
        {
            let mut stmt = tx.prepare(
                "DELETE FROM collection_items WHERE collection_id = ?1 AND photo_path = ?2",
            )?;
            for path in paths {
                removed += stmt.execute(params![album_id, path.to_string_lossy().as_ref()])?;
            }
        }
        tx.commit()?;
        Ok(removed)
    }

    pub fn albums_for_photo(&self, path: &Path) -> Result<Vec<i64>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT collection_id FROM collection_items
             WHERE photo_path = ?1
             ORDER BY collection_id ASC",
        )?;
        let rows = stmt.query_map(params![path.to_string_lossy().as_ref()], |row| row.get(0))?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    // ── People Tagging CRUD ──────────────────────────────────────────────────

    pub fn list_people(&self) -> Result<Vec<PersonRecord>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT pe.id, pe.name, COUNT(p.path)
             FROM people pe
             LEFT JOIN photo_people pp ON pp.person_id = pe.id
             LEFT JOIN photos p ON p.path = pp.photo_path
             GROUP BY pe.id, pe.name
             ORDER BY pe.name COLLATE NOCASE ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(PersonRecord {
                id: row.get(0)?,
                name: row.get(1)?,
                photo_count: row.get::<_, i64>(2)?.max(0) as usize,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    pub fn create_or_get_person(&self, name: &str) -> Result<i64, DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Person name cannot be empty".to_owned(),
            ));
        }
        if let Some(existing_id) = self
            .conn
            .query_row(
                "SELECT id FROM people WHERE name = ?1 COLLATE NOCASE",
                params![trimmed],
                |row| row.get::<_, i64>(0),
            )
            .optional()?
        {
            return Ok(existing_id);
        }
        self.conn
            .execute("INSERT INTO people (name) VALUES (?1)", params![trimmed])?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn rename_person(&self, id: i64, name: &str) -> Result<(), DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Person name cannot be empty".to_owned(),
            ));
        }
        self.conn.execute(
            "UPDATE people SET name = ?1 WHERE id = ?2",
            params![trimmed, id],
        )?;
        Ok(())
    }

    pub fn delete_person(&self, id: i64) -> Result<(), DbError> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM photo_people WHERE person_id = ?1", params![id])?;
        tx.execute("DELETE FROM people WHERE id = ?1", params![id])?;
        tx.commit()?;
        Ok(())
    }

    pub fn tag_person_on_photos(
        &self,
        person_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        let tx = self.conn.unchecked_transaction()?;
        let mut tagged = 0usize;
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO photo_people (person_id, photo_path) VALUES (?1, ?2)",
            )?;
            for path in paths {
                tagged += stmt.execute(params![person_id, path.to_string_lossy().as_ref()])?;
            }
        }
        tx.commit()?;
        Ok(tagged)
    }

    pub fn untag_person_from_photos(
        &self,
        person_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        let tx = self.conn.unchecked_transaction()?;
        let mut removed = 0usize;
        {
            let mut stmt =
                tx.prepare("DELETE FROM photo_people WHERE person_id = ?1 AND photo_path = ?2")?;
            for path in paths {
                removed += stmt.execute(params![person_id, path.to_string_lossy().as_ref()])?;
            }
        }
        tx.commit()?;
        Ok(removed)
    }

    pub fn people_for_photo(&self, path: &Path) -> Result<Vec<i64>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT person_id FROM photo_people
             WHERE photo_path = ?1
             ORDER BY person_id ASC",
        )?;
        let rows = stmt.query_map(params![path.to_string_lossy().as_ref()], |row| row.get(0))?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    // ── Smart Collections CRUD ───────────────────────────────────────────────

    /// Seeds default Smart Collections (`"5-Star Picks"`, `"Edited Photos"`, `"High ISO (1600+)"`)
    /// only when the `smart_collections` table is empty.
    pub fn ensure_default_smart_collections(&self) -> Result<(), DbError> {
        let existing: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM smart_collections", [], |row| {
                    row.get(0)
                })?;
        if existing > 0 {
            return Ok(());
        }

        let defaults = [
            (
                "5-Star Picks",
                SmartCollectionRule {
                    min_rating: 5,
                    ..Default::default()
                },
            ),
            (
                "Edited Photos",
                SmartCollectionRule {
                    edited_only: true,
                    ..Default::default()
                },
            ),
            (
                "High ISO (1600+)",
                SmartCollectionRule {
                    min_iso: Some(1600),
                    ..Default::default()
                },
            ),
        ];

        for (name, rule) in defaults {
            self.create_smart_collection(name, &rule)?;
        }
        Ok(())
    }

    pub fn list_smart_collections(&self) -> Result<Vec<SmartCollection>, DbError> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, name, rule_json FROM smart_collections ORDER BY id ASC")?;
        let raw_rows: Vec<(i64, String, String)> = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);

        let mut out = Vec::with_capacity(raw_rows.len());
        for (id, name, rule_json) in raw_rows {
            let rule: SmartCollectionRule = serde_json::from_str(&rule_json).unwrap_or_default();
            let photo_count = self.count_matching_rule(&rule)?;
            out.push(SmartCollection {
                id,
                name,
                rule,
                photo_count,
            });
        }
        Ok(out)
    }

    pub fn create_smart_collection(
        &self,
        name: &str,
        rule: &SmartCollectionRule,
    ) -> Result<i64, DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Smart collection name cannot be empty".to_owned(),
            ));
        }
        let rule_json = serde_json::to_string(rule)?;
        self.conn.execute(
            "INSERT INTO smart_collections (name, rule_json) VALUES (?1, ?2)",
            params![trimmed, rule_json],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn update_smart_collection(
        &self,
        id: i64,
        name: &str,
        rule: &SmartCollectionRule,
    ) -> Result<(), DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Smart collection name cannot be empty".to_owned(),
            ));
        }
        let rule_json = serde_json::to_string(rule)?;
        self.conn.execute(
            "UPDATE smart_collections SET name = ?1, rule_json = ?2 WHERE id = ?3",
            params![trimmed, rule_json, id],
        )?;
        Ok(())
    }

    pub fn delete_smart_collection(&self, id: i64) -> Result<(), DbError> {
        self.conn
            .execute("DELETE FROM smart_collections WHERE id = ?1", params![id])?;
        Ok(())
    }

    pub fn get_smart_collection(&self, id: i64) -> Result<Option<SmartCollection>, DbError> {
        let row: Option<(i64, String, String)> = self
            .conn
            .query_row(
                "SELECT id, name, rule_json FROM smart_collections WHERE id = ?1",
                params![id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        let Some((id, name, rule_json)) = row else {
            return Ok(None);
        };
        let rule: SmartCollectionRule = serde_json::from_str(&rule_json).unwrap_or_default();
        let photo_count = self.count_matching_rule(&rule)?;
        Ok(Some(SmartCollection {
            id,
            name,
            rule,
            photo_count,
        }))
    }

    fn count_matching_rule(&self, rule: &SmartCollectionRule) -> Result<usize, DbError> {
        let mut clauses = Vec::new();
        let mut values = Vec::new();
        push_smart_rule_clauses(rule, &mut clauses, &mut values);

        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", clauses.join(" AND "))
        };
        let sql = format!("SELECT COUNT(*) FROM photos p{where_sql}");
        let count: i64 = self
            .conn
            .query_row(&sql, params_from_iter(values.iter()), |row| row.get(0))?;
        Ok(count.max(0) as usize)
    }

    // ── Photo Stacks ─────────────────────────────────────────────────────────

    /// Groups 2 or more photos into a new stack in the provided order (`stack_rank = 0, 1, 2, ...`).
    pub fn stack_photos(&self, paths: &[PathBuf]) -> Result<i64, DbError> {
        let mut unique_paths: Vec<String> = Vec::new();
        let mut seen = HashSet::new();
        for p in paths {
            let s = p.to_string_lossy().into_owned();
            if seen.insert(s.clone()) {
                unique_paths.push(s);
            }
        }
        if unique_paths.len() < 2 {
            return Err(DbError::InvalidArgument(
                "Stacking requires at least 2 distinct photos".to_owned(),
            ));
        }

        let tx = self.conn.unchecked_transaction()?;

        // Record any previous stack IDs so we can clean up singletons afterward.
        let mut touched_old_stacks: HashSet<i64> = HashSet::new();
        {
            let mut q = tx.prepare("SELECT stack_id FROM photos WHERE path = ?1")?;
            for p in &unique_paths {
                if let Some(Some(old_sid)) = q
                    .query_row(params![p], |row| row.get::<_, Option<i64>>(0))
                    .optional()?
                {
                    touched_old_stacks.insert(old_sid);
                }
            }
        }

        let next_stack_id: i64 = tx.query_row(
            "SELECT COALESCE(MAX(stack_id), 0) + 1 FROM photos",
            [],
            |row| row.get(0),
        )?;

        {
            let mut upd =
                tx.prepare("UPDATE photos SET stack_id = ?1, stack_rank = ?2 WHERE path = ?3")?;
            for (rank, p) in unique_paths.iter().enumerate() {
                upd.execute(params![next_stack_id, rank as i32, p])?;
            }
        }

        // Re-pack or dissolve any old stacks that lost members.
        for old_sid in touched_old_stacks {
            let mut stmt = tx.prepare(
                "SELECT path FROM photos WHERE stack_id = ?1 ORDER BY stack_rank ASC, path ASC",
            )?;
            let remaining: Vec<String> = stmt
                .query_map(params![old_sid], |row| row.get(0))?
                .collect::<Result<Vec<_>, _>>()?;
            drop(stmt);
            if remaining.len() <= 1 {
                tx.execute(
                    "UPDATE photos SET stack_id = NULL, stack_rank = 0 WHERE stack_id = ?1",
                    params![old_sid],
                )?;
            } else {
                for (idx, rem_path) in remaining.iter().enumerate() {
                    tx.execute(
                        "UPDATE photos SET stack_rank = ?1 WHERE path = ?2",
                        params![idx as i32, rem_path],
                    )?;
                }
            }
        }

        tx.commit()?;
        Ok(next_stack_id)
    }

    /// Dissolves every stack containing any of the supplied `paths`.
    pub fn unstack_photos(&self, paths: &[PathBuf]) -> Result<(), DbError> {
        if paths.is_empty() {
            return Ok(());
        }
        let tx = self.conn.unchecked_transaction()?;
        let mut stack_ids: HashSet<i64> = HashSet::new();
        {
            let mut q = tx.prepare("SELECT stack_id FROM photos WHERE path = ?1")?;
            for p in paths {
                if let Some(Some(sid)) = q
                    .query_row(params![p.to_string_lossy().as_ref()], |row| {
                        row.get::<_, Option<i64>>(0)
                    })
                    .optional()?
                {
                    stack_ids.insert(sid);
                }
            }
        }
        for sid in stack_ids {
            tx.execute(
                "UPDATE photos SET stack_id = NULL, stack_rank = 0 WHERE stack_id = ?1",
                params![sid],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Promotes `path` to be the cover photo (`stack_rank = 0`) of its stack.
    pub fn promote_to_stack_top(&self, path: &Path) -> Result<(), DbError> {
        let target_str = path.to_string_lossy().into_owned();
        let tx = self.conn.unchecked_transaction()?;

        let stack_id: Option<i64> = tx
            .query_row(
                "SELECT stack_id FROM photos WHERE path = ?1",
                params![target_str],
                |row| row.get(0),
            )
            .optional()?
            .flatten();

        let Some(sid) = stack_id else {
            tx.commit()?;
            return Ok(());
        };

        let mut stmt = tx.prepare(
            "SELECT path FROM photos WHERE stack_id = ?1 ORDER BY stack_rank ASC, path ASC",
        )?;
        let mut members: Vec<String> = stmt
            .query_map(params![sid], |row| row.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);

        if let Some(pos) = members.iter().position(|p| p == &target_str) {
            let promoted = members.remove(pos);
            members.insert(0, promoted);
            for (rank, member_path) in members.iter().enumerate() {
                tx.execute(
                    "UPDATE photos SET stack_rank = ?1 WHERE path = ?2",
                    params![rank as i32, member_path],
                )?;
            }
        }

        tx.commit()?;
        Ok(())
    }
}
