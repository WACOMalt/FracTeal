#!/usr/bin/env bash
# Builds the Android APK: Rust (cargo-ndk) + Gradle packaging.
#
#   ./build-android.sh            release APK for arm64 devices
#   ./build-android.sh x86_64     also include x86_64 (emulator)
#
# Needs: Rust with the aarch64-linux-android target, cargo-ndk, JDK 17+, and an
# Android SDK with NDK 28.2.13676358 (ANDROID_HOME / ANDROID_SDK_ROOT, or
# android/local.properties with sdk.dir=...).
set -euo pipefail
cd "$(dirname "$0")"

ABIS="arm64-v8a"
[ "${1:-}" = "x86_64" ] && ABIS="arm64-v8a,x86_64"

SDK=${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}
if [ -z "$SDK" ] && [ -f android/local.properties ]; then
  SDK=$(sed -n 's/^sdk.dir=//p' android/local.properties)
fi
[ -n "$SDK" ] || { echo "Set ANDROID_HOME to your Android SDK" >&2; exit 1; }
[ -f android/local.properties ] || echo "sdk.dir=$SDK" > android/local.properties
export ANDROID_HOME=$SDK

for t in aarch64-linux-android $( [ "$ABIS" != "arm64-v8a" ] && echo x86_64-linux-android ); do
  rustup target list --installed | grep -q "^$t\$" || rustup target add "$t"
done
command -v cargo-ndk >/dev/null || cargo install cargo-ndk

(cd android && ./gradlew assembleRelease -PrustAbis="$ABIS")
mkdir -p dist
cp android/app/build/outputs/apk/release/app-release.apk dist/fracteal.apk
echo "APK: dist/fracteal.apk"
echo "Install with: adb install -r dist/fracteal.apk"
