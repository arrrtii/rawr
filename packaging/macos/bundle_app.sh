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
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
        --install-desktop) INSTALL_DESKTOP=1 ;;
        --dmg) BUILD_DMG=1 ;;
        *)
            echo "Unknown option: $arg" >&2
            echo "Usage: $0 [--skip-build] [--install-desktop] [--dmg]" >&2
            exit 1
            ;;
    esac
done

if [[ "$SKIP_BUILD" -eq 0 ]]; then
    echo "==> Building release binary (rawr-app)..."
    cargo build --release -p rawr-app --manifest-path "$ROOT_DIR/Cargo.toml"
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
	<string>0.1.0</string>
	<key>CFBundleVersion</key>
	<string>0.1.0</string>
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

plutil -lint "$CONTENTS_DIR/Info.plist"

xattr -cr "$APP_DIR"
if [[ -n "${APPLE_SIGN_IDENTITY:-}" ]]; then
    echo "==> Code signing $APP_DIR with Developer ID ($APPLE_SIGN_IDENTITY)..."
    if [[ -f "$FRAMEWORKS_DIR/libwebgpu_dawn.dylib" ]]; then
        codesign --force --deep --options runtime --timestamp --sign "$APPLE_SIGN_IDENTITY" "$FRAMEWORKS_DIR/libwebgpu_dawn.dylib"
    fi
    codesign --force --deep --options runtime --timestamp --sign "$APPLE_SIGN_IDENTITY" "$APP_DIR"
else
    echo "==> Code signing $APP_DIR (ad-hoc)..."
    codesign --force --deep --sign - "$APP_DIR"
fi
codesign --verify --deep --strict "$APP_DIR"

echo "==> Packaging $ZIP_PATH..."
rm -f "$ZIP_PATH"
ditto -c -k --sequesterRsrc --keepParent "$APP_DIR" "$ZIP_PATH"

notarize_archive() {
    local archive_path="$1"
    if [[ -n "${APPLE_NOTARY_PROFILE:-}" ]]; then
        xcrun notarytool submit "$archive_path" \
            --keychain-profile "$APPLE_NOTARY_PROFILE" \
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
if [[ -n "${APPLE_NOTARY_PROFILE:-}" ]]; then
    SHOULD_NOTARIZE=1
elif [[ -n "${APPLE_ID:-}" && -n "${APPLE_TEAM_ID:-}" && -n "${APPLE_APP_PASSWORD:-}" ]]; then
    SHOULD_NOTARIZE=1
fi

if [[ "$SHOULD_NOTARIZE" -eq 1 ]]; then
    echo "==> Submitting $ZIP_PATH for Apple notarization..."
    notarize_archive "$ZIP_PATH"
    echo "==> Stapling notarization ticket to $APP_DIR..."
    xcrun stapler staple "$APP_DIR"
    xcrun stapler validate "$APP_DIR"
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
    if [[ -n "${APPLE_SIGN_IDENTITY:-}" ]]; then
        echo "==> Code signing $DMG_PATH..."
        codesign --force --timestamp --sign "$APPLE_SIGN_IDENTITY" "$DMG_PATH"
    fi
    if [[ "$SHOULD_NOTARIZE" -eq 1 ]]; then
        echo "==> Submitting $DMG_PATH for Apple notarization..."
        notarize_archive "$DMG_PATH"
        echo "==> Stapling notarization ticket to $DMG_PATH..."
        xcrun stapler staple "$DMG_PATH"
        xcrun stapler validate "$DMG_PATH"
    fi
fi

if [[ "$INSTALL_DESKTOP" -eq 1 ]]; then
    echo "==> Installing to ~/Desktop/rawr.app and refreshing LaunchServices..."
    rm -rf "$HOME/Desktop/rawr.app"
    ditto "$APP_DIR" "$HOME/Desktop/rawr.app"
    xattr -cr "$HOME/Desktop/rawr.app"
    codesign --verify --deep --strict "$HOME/Desktop/rawr.app"
    /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$HOME/Desktop/rawr.app"
fi

echo "==> Done: $APP_DIR"
