import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'

function parseSemver(version: string): [number, number, number] {
	const match = /^(\d+)\.(\d+)\.(\d+)$/.exec(version.trim())
	if (!match) {
		throw new Error(`Invalid X.Y.Z version: ${version}`)
	}
	return [Number(match[1]), Number(match[2]), Number(match[3])]
}

function computeNextVersion(current: string, bump: string): string {
	const [major, minor, patch] = parseSemver(current)
	if (bump === 'patch') return `${major}.${minor}.${patch + 1}`
	if (bump === 'minor') return `${major}.${minor + 1}.0`
	if (bump === 'major') return `${major + 1}.0.0`
	parseSemver(bump)
	return bump
}

function readGit(args: string[]): string {
	return execFileSync('git', args, {
		encoding: 'utf8',
		stdio: ['ignore', 'pipe', 'ignore'],
	}).trim()
}

const args = process.argv.slice(2)
const dryRun = args.includes('--dry-run')
const bumpArg = args.find((a) => !a.startsWith('-')) ?? 'patch'

const pkgPath = resolve('package.json')
const pkgRaw = readFileSync(pkgPath, 'utf8')
const pkg = JSON.parse(pkgRaw) as { version: string }
const currentVersion = pkg.version
const nextVersion = computeNextVersion(currentVersion, bumpArg)
const tagName = `v${nextVersion}`

const dirty = readGit(['status', '--porcelain'])
if (!dryRun && dirty) {
	console.error('Refusing release on dirty working tree. Commit or stash changes first.')
	process.exit(1)
}

let lastTag: string
try {
	lastTag = readGit(['describe', '--tags', '--abbrev=0'])
} catch {
	lastTag = ''
}

const range = lastTag ? `${lastTag}..HEAD` : 'HEAD'
const commits = readGit(['log', range, '--pretty=format:- %s (%h)'])

console.log(`Kiwy Release ${dryRun ? '(DRY RUN)' : ''}`)
console.log(`Current version: ${currentVersion}`)
console.log(`Next version:    ${nextVersion} (tag ${tagName})`)
console.log(`Changes since ${lastTag || 'initial commit'}:`)
console.log(commits || '- (no commits)')

if (dryRun) {
	console.log('\nDry run complete. No files, commits, or tags were modified.')
	process.exit(0)
}

const updatedPkg = pkgRaw.replace(`"version": "${currentVersion}"`, `"version": "${nextVersion}"`)
writeFileSync(pkgPath, updatedPkg, 'utf8')

execFileSync('git', ['add', 'package.json'], { stdio: 'inherit' })
execFileSync('git', ['commit', '-m', `chore(release): ${tagName}`], { stdio: 'inherit' })
execFileSync('git', ['tag', '-a', tagName, '-m', `Release ${tagName}`], { stdio: 'inherit' })

console.log(`\nCreated local release commit and tag ${tagName}.`)
console.log('Review with `git show HEAD`, then push explicitly when ready: git push --follow-tags')
