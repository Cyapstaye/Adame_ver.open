// electron-builder afterPack hook (runs after the .app is assembled, BEFORE
// code signing).
//
// Strips extended attributes from the packaged app. macOS `codesign` rejects
// bundles whose files carry com.apple.FinderInfo / resource-fork xattrs with
// "resource fork, Finder information, or similar detritus not allowed". Those
// xattrs leak in from the source tree (this project lives under an
// iCloud-synced Desktop, so most files have them). Clearing them here makes
// signing reproducible regardless of where the repo sits.
//
// CommonJS (.cjs) because package.json sets "type": "module".

const { execFileSync } = require('node:child_process')

exports.default = async function afterPack(context) {
  if (context.electronPlatformName !== 'darwin') return
  const appName = context.packager.appInfo.productFilename
  const appPath = `${context.appOutDir}/${appName}.app`
  execFileSync('xattr', ['-cr', appPath], { stdio: 'inherit' })
  console.log(`  • afterPack: cleared extended attributes on ${appName}.app`)
}
