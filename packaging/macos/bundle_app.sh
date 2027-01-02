#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
APP_DIR="$DIST_DIR/rawr.app"
CONTENTS_DIR="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
FRAMEWORKS_DIR="$CONTENTS_DIR/Frameworks"
RESOURCES_DIR="$CONTENTS_DIR/Resources"
BIN_SRC="$ROOT_DIR/target/release/rawr"
DAWN_SRC="$ROOT_DIR/target/release/libwebgpu_dawn.dylib"
ARCH="$(uname -m)"
ZIP_PATH="$DIST_DIR/rawr-macos-${ARCH}.zip"
DMG_PATH="$DIST_DIR/rawr-macos-${ARCH}.dmg"

SKIP_BUILD=0
INSTALL_DESKTOP=0
BUILD_DMG=0
FORCE_ADHOC=0
SKIP_NOTARIZE=0
UPLOAD_TAG=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-build) SKIP_BUILD=1; shift ;;
        --install-desktop) INSTALL_DESKTOP=1; shift ;;
        --dmg) BUILD_DMG=1; shift ;;
        --adhoc) FORCE_ADHOC=1; shift ;;
        --no-notarize) SKIP_NOTARIZE=1; shift ;;
        --upload-release)
            if [[ $# -lt 2 || -z "${2:-}" ]]; then
                echo "Error: --upload-release requires a release tag (e.g. v0.1.0)" >&2
                exit 1
            fi
            UPLOAD_TAG="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1" >&2
            echo "Usage: $0 [--skip-build] [--install-desktop] [--dmg] [--adhoc] [--no-notarize] [--upload-release <tag>]" >&2
            exit 1
            ;;
    esac
done

RELEASE_TAG="${UPLOAD_TAG:-${RAWR_RELEASE_TAG:-}}"
CARGO_VERSION="$(awk -F'"' '/^version = / { print $2; exit }' "$ROOT_DIR/Cargo.toml")"
BUNDLE_VERSION="${RELEASE_TAG#v}"
if [[ -z "$BUNDLE_VERSION" ]]; then
    BUNDLE_VERSION="${CARGO_VERSION:-0.3.0}"
fi

if [[ "$SKIP_BUILD" -eq 1 && -n "$UPLOAD_TAG" && "${UPLOAD_TAG#v}" != "$CARGO_VERSION" ]]; then
    echo "Error: --skip-build cannot be combined with --upload-release $UPLOAD_TAG when Cargo.toml version is $CARGO_VERSION" >&2
    exit 1
fi

if [[ "$SKIP_BUILD" -eq 0 ]]; then
    echo "==> Building release binary (rawr-app, version $BUNDLE_VERSION)..."
    RAWR_RELEASE_TAG="$RELEASE_TAG" cargo build --release -p rawr-app --manifest-path "$ROOT_DIR/Cargo.toml"
fi

if [[ ! -f "$BIN_SRC" ]]; then
    echo "Error: release binary not found at $BIN_SRC" >&2
    exit 1
fi

# Preserve an existing .icns if present in dist/rawr.app before recreating the bundle
TMP_ICNS=""
TMP_DMG_DIR=""
if [[ -f "$RESOURCES_DIR/rawr.icns" ]]; then
    TMP_ICNS="$(mktemp -t rawr_icns.XXXXXX)"
    cp "$RESOURCES_DIR/rawr.icns" "$TMP_ICNS"
elif [[ -f "$ROOT_DIR/assets/rawr.icns" ]]; then
    TMP_ICNS="$(mktemp -t rawr_icns.XXXXXX)"
    cp "$ROOT_DIR/assets/rawr.icns" "$TMP_ICNS"
elif [[ -f "$ROOT_DIR/packaging/macos/rawr.icns" ]]; then
    TMP_ICNS="$(mktemp -t rawr_icns.XXXXXX)"
    cp "$ROOT_DIR/packaging/macos/rawr.icns" "$TMP_ICNS"
fi

cleanup() {
    if [[ -n "$TMP_ICNS" && -f "$TMP_ICNS" ]]; then
        rm -f "$TMP_ICNS"
    fi
    if [[ -n "$TMP_DMG_DIR" && -d "$TMP_DMG_DIR" ]]; then
        rm -rf "$TMP_DMG_DIR"
    fi
}
trap cleanup EXIT

echo "==> Assembling $APP_DIR..."
rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$FRAMEWORKS_DIR" "$RESOURCES_DIR"

cp "$BIN_SRC" "$MACOS_DIR/rawr"
chmod +x "$MACOS_DIR/rawr"

if [[ -f "$DAWN_SRC" ]]; then
    cp "$DAWN_SRC" "$FRAMEWORKS_DIR/libwebgpu_dawn.dylib"
    if ! otool -l "$MACOS_DIR/rawr" | grep -q '@executable_path/../Frameworks'; then
        install_name_tool -add_rpath "@executable_path/../Frameworks" "$MACOS_DIR/rawr"
    fi
fi

if [[ -n "$TMP_ICNS" && -f "$TMP_ICNS" ]]; then
    cp "$TMP_ICNS" "$RESOURCES_DIR/rawr.icns"
    chmod 644 "$RESOURCES_DIR/rawr.icns"
fi

cat > "$CONTENTS_DIR/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key>
	<string>en</string>
	<key>CFBundleDisplayName</key>
	<string>RAWr</string>
	<key>CFBundleExecutable</key>
	<string>rawr</string>
	<key>CFBundleIconFile</key>
	<string>rawr</string>
	<key>CFBundleIdentifier</key>
	<string>org.rawr.rawr</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>RAWr</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>CFBundleShortVersionString</key>
	<string>0.3.0</string>
	<key>CFBundleVersion</key>
	<string>0.3.0</string>
	<key>LSApplicationCategoryType</key>
	<string>public.app-category.photography</string>
	<key>LSMinimumSystemVersion</key>
	<string>13.0</string>
	<key>NSHighResolutionCapable</key>
	<true/>
	<key>NSSupportsAutomaticGraphicsSwitching</key>
	<true/>
	<key>CFBundleDocumentTypes</key>
	<array>
		<dict>
			<key>CFBundleTypeName</key>
			<string>Camera RAW Image</string>
			<key>CFBundleTypeRole</key>
			<string>Editor</string>
			<key>LSHandlerRank</key>
			<string>Alternate</string>
			<key>LSItemContentTypes</key>
			<array>
				<string>public.camera-raw-image</string>
				<string>com.canon.cr3-raw-image</string>
				<string>com.canon.cr2-raw-image</string>
				<string>com.canon.crw-raw-image</string>
				<string>com.adobe.raw-image</string>
				<string>com.sony.arw-raw-image</string>
				<string>com.nikon.raw-image</string>
				<string>com.fuji.raw-image</string>
				<string>com.olympus.raw-image</string>
				<string>com.panasonic.rw2-raw-image</string>
				<string>com.pentax.raw-image</string>
				<string>com.leica.raw-image</string>
				<string>com.hasselblad.3fr-raw-image</string>
				<string>com.phaseone.iiq-raw-image</string>
			</array>
			<key>CFBundleTypeExtensions</key>
			<array>
				<string>arw</string>
				<string>cr2</string>
				<string>cr3</string>
				<string>crw</string>
				<string>nef</string>
				<string>nrw</string>
				<string>raf</string>
				<string>orf</string>
				<string>ori</string>
				<string>rw2</string>
				<string>dng</string>
				<string>pef</string>
				<string>rwl</string>
				<string>srw</string>
				<string>3fr</string>
				<string>fff</string>
				<string>iiq</string>
				<string>x3f</string>
				<string>erf</string>
				<string>mef</string>
				<string>mos</string>
				<string>mrw</string>
				<string>kdc</string>
				<string>dcr</string>
				<string>dcs</string>
				<string>ari</string>
				<string>crm</string>
				<string>qtk</string>
				<string>raw</string>
				<string>ARW</string>
				<string>CR2</string>
				<string>CR3</string>
				<string>CRW</string>
				<string>NEF</string>
				<string>NRW</string>
				<string>RAF</string>
				<string>ORF</string>
				<string>ORI</string>
				<string>RW2</string>
				<string>DNG</string>
				<string>PEF</string>
				<string>RWL</string>
				<string>SRW</string>
				<string>3FR</string>
				<string>FFF</string>
				<string>IIQ</string>
				<string>X3F</string>
				<string>ERF</string>
				<string>MEF</string>
				<string>MOS</string>
				<string>MRW</string>
				<string>KDC</string>
				<string>DCR</string>
				<string>DCS</string>
				<string>ARI</string>
				<string>CRM</string>
				<string>QTK</string>
				<string>RAW</string>
			</array>
		</dict>
		<dict>
			<key>CFBundleTypeName</key>
			<string>Image</string>
			<key>CFBundleTypeRole</key>
			<string>Editor</string>
			<key>LSHandlerRank</key>
			<string>Alternate</string>
			<key>LSItemContentTypes</key>
			<array>
				<string>public.image</string>
				<string>public.jpeg</string>
				<string>public.png</string>
				<string>public.tiff</string>
				<string>org.webmproject.webp</string>
			</array>
			<key>CFBundleTypeExtensions</key>
			<array>
				<string>jpg</string>
				<string>jpeg</string>
				<string>png</string>
				<string>tif</string>
				<string>tiff</string>
				<string>webp</string>
				<string>JPG</string>
				<string>JPEG</string>
				<string>PNG</string>
				<string>TIF</string>
				<string>TIFF</string>
				<string>WEBP</string>
			</array>
		</dict>
		<dict>
			<key>CFBundleTypeName</key>
			<string>Folder</string>
			<key>CFBundleTypeRole</key>
			<string>Viewer</string>
			<key>LSHandlerRank</key>
			<string>Alternate</string>
			<key>LSItemContentTypes</key>
			<array>
				<string>public.folder</string>
			</array>
		</dict>
	</array>
</dict>
</plist>
PLIST

plutil -replace CFBundleShortVersionString -string "$BUNDLE_VERSION" "$CONTENTS_DIR/Info.plist"
plutil -replace CFBundleVersion -string "$BUNDLE_VERSION" "$CONTENTS_DIR/Info.plist"
plutil -lint "$CONTENTS_DIR/Info.plist"

# Auto-detect local Developer ID Application certificate from macOS Keychain
# (keeps signing certificates strictly local; never requires GitHub Secrets).
SIGN_IDENTITY="${APPLE_SIGN_IDENTITY:-}"
if [[ "$FORCE_ADHOC" -eq 0 && -z "$SIGN_IDENTITY" ]]; then
    SIGN_IDENTITY="$(security find-identity -v -p codesigning 2>/dev/null \
        | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' \
        | head -n 1 || true)"
fi

xattr -cr "$APP_DIR"
if [[ "$FORCE_ADHOC" -eq 0 && -n "$SIGN_IDENTITY" ]]; then
    echo "==> Code signing $APP_DIR with local Developer ID ($SIGN_IDENTITY)..."
    if [[ -f "$FRAMEWORKS_DIR/libwebgpu_dawn.dylib" ]]; then
        codesign --force --deep --options runtime --timestamp --sign "$SIGN_IDENTITY" "$FRAMEWORKS_DIR/libwebgpu_dawn.dylib"
    fi
    codesign --force --deep --options runtime --timestamp --sign "$SIGN_IDENTITY" "$APP_DIR"
else
    echo "==> Code signing $APP_DIR (ad-hoc)..."
    codesign --force --deep --sign - "$APP_DIR"
fi
codesign --verify --deep --strict "$APP_DIR"

echo "==> Packaging $ZIP_PATH..."
rm -f "$ZIP_PATH"
ditto -c -k --sequesterRsrc --keepParent "$APP_DIR" "$ZIP_PATH"

NOTARY_PROFILE="${APPLE_NOTARY_PROFILE:-}"
if [[ "$SKIP_NOTARIZE" -eq 0 && "$FORCE_ADHOC" -eq 0 && -n "$SIGN_IDENTITY" && -z "$NOTARY_PROFILE" && -z "${APPLE_ID:-}" ]]; then
    if xcrun notarytool history --keychain-profile "rawr-notary" >/dev/null 2>&1; then
        NOTARY_PROFILE="rawr-notary"
        echo "==> Auto-detected local notarytool keychain profile: $NOTARY_PROFILE"
    fi
fi

notarize_archive() {
    local archive_path="$1"
    if [[ -n "$NOTARY_PROFILE" ]]; then
        xcrun notarytool submit "$archive_path" \
            --keychain-profile "$NOTARY_PROFILE" \
            --wait
    else
        xcrun notarytool submit "$archive_path" \
            --apple-id "$APPLE_ID" \
            --team-id "$APPLE_TEAM_ID" \
            --password "$APPLE_APP_PASSWORD" \
            --wait
    fi
}

SHOULD_NOTARIZE=0
if [[ "$SKIP_NOTARIZE" -eq 0 && "$FORCE_ADHOC" -eq 0 && -n "$SIGN_IDENTITY" ]]; then
    if [[ -n "$NOTARY_PROFILE" ]]; then
        SHOULD_NOTARIZE=1
    elif [[ -n "${APPLE_ID:-}" && -n "${APPLE_TEAM_ID:-}" && -n "${APPLE_APP_PASSWORD:-}" ]]; then
        SHOULD_NOTARIZE=1
    fi
fi

if [[ "$SHOULD_NOTARIZE" -eq 1 ]]; then
    echo "==> Submitting $ZIP_PATH for Apple notarization..."
    notarize_archive "$ZIP_PATH"
    echo "==> Stapling notarization ticket to $APP_DIR..."
    xcrun stapler staple "$APP_DIR"
    xcrun stapler validate "$APP_DIR"
    spctl --assess --type execute -vvv "$APP_DIR"
    echo "==> Re-packaging stapled $ZIP_PATH..."
    rm -f "$ZIP_PATH"
    ditto -c -k --sequesterRsrc --keepParent "$APP_DIR" "$ZIP_PATH"
fi

if [[ "$BUILD_DMG" -eq 1 ]]; then
    echo "==> Creating DMG $DMG_PATH..."
    TMP_DMG_DIR="$(mktemp -d -t rawr_dmg.XXXXXX)"
    ditto "$APP_DIR" "$TMP_DMG_DIR/rawr.app"
    ln -s /Applications "$TMP_DMG_DIR/Applications"
    rm -f "$DMG_PATH"
    hdiutil create -volname RAWr -srcfolder "$TMP_DMG_DIR" -ov -format UDZO "$DMG_PATH"
    if [[ "$FORCE_ADHOC" -eq 0 && -n "$SIGN_IDENTITY" ]]; then
        echo "==> Code signing $DMG_PATH..."
        codesign --force --timestamp --sign "$SIGN_IDENTITY" "$DMG_PATH"
    fi
    if [[ "$SHOULD_NOTARIZE" -eq 1 ]]; then
        echo "==> Submitting $DMG_PATH for Apple notarization..."
        notarize_archive "$DMG_PATH"
        echo "==> Stapling notarization ticket to $DMG_PATH..."
        xcrun stapler staple "$DMG_PATH"
        xcrun stapler validate "$DMG_PATH"
    fi
    hdiutil verify "$DMG_PATH"
fi

if [[ "$INSTALL_DESKTOP" -eq 1 ]]; then
    echo "==> Installing to ~/Desktop/rawr.app and refreshing LaunchServices..."
    rm -rf "$HOME/Desktop/rawr.app"
    ditto "$APP_DIR" "$HOME/Desktop/rawr.app"
    xattr -cr "$HOME/Desktop/rawr.app"
    codesign --verify --deep --strict "$HOME/Desktop/rawr.app"
    /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$HOME/Desktop/rawr.app"
fi

if [[ -n "$UPLOAD_TAG" ]]; then
    if ! command -v gh >/dev/null 2>&1; then
        echo "Error: GitHub CLI (gh) is required for --upload-release" >&2
        exit 1
    fi
    UPLOAD_FILES=("$ZIP_PATH")
    if [[ "$BUILD_DMG" -eq 1 && -f "$DMG_PATH" ]]; then
        UPLOAD_FILES+=("$DMG_PATH")
    fi
    echo "==> Uploading signed macOS release artifacts to GitHub Release $UPLOAD_TAG..."
    gh release upload "$UPLOAD_TAG" "${UPLOAD_FILES[@]}" --clobber

    TMP_SUMS_DIR="$(mktemp -d -t rawr_sums.XXXXXX)"
    EXISTING_SUMS="$TMP_SUMS_DIR/SHA256SUMS.txt"
    MERGED_SUMS="$TMP_SUMS_DIR/SHA256SUMS.merged.txt"
    gh release download "$UPLOAD_TAG" --pattern "SHA256SUMS.txt" --dir "$TMP_SUMS_DIR" 2>/dev/null || touch "$EXISTING_SUMS"
    grep -vE "  (rawr-macos-${ARCH}\.zip|rawr-macos-${ARCH}\.dmg)\$" "$EXISTING_SUMS" > "$MERGED_SUMS" || true
    for f in "${UPLOAD_FILES[@]}"; do
        (cd "$DIST_DIR" && shasum -a 256 "$(basename "$f")") >> "$MERGED_SUMS"
    done
    LC_ALL=C sort -k2 "$MERGED_SUMS" > "$DIST_DIR/SHA256SUMS.txt"
    gh release upload "$UPLOAD_TAG" "$DIST_DIR/SHA256SUMS.txt" --clobber
    rm -rf "$TMP_SUMS_DIR"
    echo "==> Updated GitHub Release $UPLOAD_TAG and SHA256SUMS.txt."
fi

echo "==> Done: $APP_DIR"
