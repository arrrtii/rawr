//! Only the configured repository and known asset names can form URLs.
//! Release notes are displayed as plain text, never interpreted as markup.
use crate::i18n::tr;
use semver::Version;
use serde::Deserialize;
use std::{io::Read, time::Duration};

const API: &str = "https://api.github.com/repos/arrrtii/rawr/releases/latest";
pub(super) const RELEASES: &str = "https://github.com/arrrtii/rawr/releases";
const MAX_METADATA: u64 = 1024 * 1024;
const MAX_PACKAGE: u64 = 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Platform {
    Windows,
    Linux,
    Mac,
}
impl Platform {
    pub fn host() -> Option<Self> {
        match (std::env::consts::OS, std::env::consts::ARCH) {
            ("windows", "x86_64") => Some(Self::Windows),
            ("linux", "x86_64") => Some(Self::Linux),
            ("macos", "aarch64") => Some(Self::Mac),
            _ => None,
        }
    }
    pub fn asset(self) -> &'static str {
        match self {
            Self::Windows => "rawr-windows-x86_64.zip",
            Self::Linux => "rawr-linux-x86_64.tar.gz",
            Self::Mac => "rawr-macos-arm64.dmg",
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Package {
    pub platform: Platform,
    pub size: u64,
    pub digest: [u8; 32],
}
#[derive(Clone, Debug)]
pub(super) struct Release {
    pub tag: String,
    pub version: Version,
    pub notes: String,
    pub package: Option<Package>,
}
impl Release {
    pub fn page(&self) -> String {
        format!("{RELEASES}/tag/{}", self.tag)
    }
}
#[derive(Deserialize)]
struct GitHub {
    tag_name: String,
    draft: bool,
    prerelease: bool,
    body: Option<String>,
    assets: Vec<Asset>,
}
#[derive(Deserialize)]
struct Asset {
    name: String,
    state: String,
    size: u64,
    digest: Option<String>,
}

pub(super) fn current() -> Version {
    option_env!("RAWR_RELEASE_TAG")
        .and_then(|v| Version::parse(v.trim_start_matches('v')).ok())
        .unwrap_or_else(|| {
            Version::parse(env!("CARGO_PKG_VERSION"))
                .expect("Cargo always supplies a semantic version")
        })
}
fn checksum(text: &str) -> Option<[u8; 32]> {
    let hex = text.strip_prefix("sha256:")?;
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut bytes = [0; 32];
    for (i, pair) in hex.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        bytes[i] = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    Some(bytes)
}
pub(super) fn parse(
    bytes: &[u8],
    installed: &Version,
    host: Option<Platform>,
) -> Result<Option<Release>, String> {
    let data: GitHub = serde_json::from_slice(bytes)
        .map_err(|e| tr_format!("Invalid GitHub response ({0}).", e))?;
    if data.draft || data.prerelease {
        return Ok(None);
    }
    let tag = data.tag_name;
    let version = Version::parse(tag.strip_prefix('v').unwrap_or(&tag))
        .map_err(|_| tr("Unrecognized release version.").to_owned())?;
    if tag.len() > 64 || !version.pre.is_empty() || !version.cmp_precedence(installed).is_gt() {
        return Ok(None);
    }
    let package = host.and_then(|platform| {
        let mut files = data.assets.iter().filter(|a| a.name == platform.asset());
        let file = files.next()?;
        if files.next().is_some()
            || file.state != "uploaded"
            || !(1..=MAX_PACKAGE).contains(&file.size)
        {
            return None;
        }
        Some(Package {
            platform,
            size: file.size,
            digest: checksum(file.digest.as_deref()?)?,
        })
    });
    let notes = data
        .body
        .unwrap_or_default()
        .chars()
        .filter(|c| !c.is_control() || *c == '\n')
        .take(2400)
        .collect();
    Ok(Some(Release {
        tag,
        version,
        notes,
        package,
    }))
}

fn agent(download: bool) -> ureq::Agent {
    ureq::Agent::new_with_config(
        ureq::config::Config::builder()
            .user_agent("RAWr-desktop-updater")
            .https_only(true)
            .max_redirects(if download { 5 } else { 0 })
            .timeout_connect(Some(Duration::from_secs(8)))
            .timeout_global(Some(Duration::from_secs(if download { 900 } else { 15 })))
            .timeout_per_read(Some(Duration::from_secs(15)))
            .build(),
    )
}

pub(super) fn latest(installed: &Version) -> Result<Option<Release>, String> {
    let resp = agent(false)
        .get(API)
        .header("Accept", "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28")
        .call()
        .map_err(|e| tr_format!("Could not check GitHub for updates ({0}).", e))?;
    if resp.status().as_u16() != 200 {
        return Err(tr("Unexpected response from GitHub.").into());
    }
    let mut data = Vec::new();
    resp.into_body()
        .into_reader()
        .take(MAX_METADATA + 1)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    if data.len() as u64 > MAX_METADATA {
        return Err(tr("Release information is too large.").into());
    }
    parse(&data, installed, Platform::host())
}
pub(super) fn stream(release: &Release, package: &Package) -> Result<impl Read, String> {
    let url = format!(
        "{RELEASES}/download/{}/{}",
        release.tag,
        package.platform.asset()
    );
    let response = agent(true)
        .get(&url)
        .call()
        .map_err(|e| tr_format!("Could not download the update ({0}).", e))?;
    if response.status().as_u16() != 200
        || response
            .body()
            .content_length()
            .is_some_and(|n| n != package.size)
    {
        return Err(tr("GitHub returned an unexpected package size or status.").into());
    }
    Ok(response.into_body().into_reader())
}
