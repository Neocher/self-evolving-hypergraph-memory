// The trust gate of this project's proofs in place, for verus, checked the way `pdd-kit tool <backend> trust` checks
// them: every assumption the tool's own output shows (the assumptions in Verus's account of each crate) carries its own
// `// TRUSTED: <why>` comment directly above it, no TRUSTED comment sits on nothing, and an assume or an admit fails
// whatever comment it has. For Verus it also expands each crate as the build and as the verifier compiles it and fails
// on any difference, and it verifies each proof-oriented test and requires each refuted one to fail. It needs Node.js
// 18 or later; for Verus, cargo and Verus 0.2026.11.29.f823b28, the verus on PATH or, when PATH has none, the release
// in pdd-kit's tools folder, which it finds itself (it stops when that Verus is another release).
// `pdd-kit tool <backend> trust-gate` wrote it from the code of `pdd-kit tool <backend> trust`, so both decide alike;
// it adds its backend to the ones this file serves, and writes it again for a newer pdd-kit or Verus.
//
//   node .github/pdd-kit/trust-gate.mjs verus [--crate <dir>] [--files <file,...>] [--expect <trusted.txt>]
//   node .github/pdd-kit/trust-gate.mjs --help
//
// It exits 0 only when the account is justified, 1 when it isn't or can't be read, and 2 on a backend it doesn't serve
// or a mistake in its arguments. --help alone, or right after a backend, prints how to call it and exits 0.
// pdd-kit trust gate for: verus
import * as node_async_hooks from "node:async_hooks";
import * as node_child_process from "node:child_process";
import * as node_crypto from "node:crypto";
import * as node_fs from "node:fs";
import * as node_fs_promises from "node:fs/promises";
import * as node_os from "node:os";
import * as node_path from "node:path";

const verusGate = await (async () => {
// printed-path.ts
const module_workflows_lib_printed_path = (() => {
/**
 * How an account prints a path a project chose, and text a tool wrote. It imports nothing, since the committed trust
 * gates carry it.
 */
/**
 * A path as an account prints it: as it is, unless it holds a control character a terminal acts on (C0, DEL or C1) or
 * starts with `"`. Then it is quoted as JSON writes a string, with DEL and each C1 control written as `\u00XX` too, so a
 * name can't drive the terminal, and no two paths print alike.
 */
function printedPath(path) {
    if (!/^"|[\u0000-\u001f\u007f-\u009f]/.test(path))
        return path;
    return JSON.stringify(path).replace(/[\u007f-\u009f]/g, char => `\\u${char.charCodeAt(0).toString(16).padStart(4, "0")}`);
}
/**
 * Text a tool wrote, in a log or its output, as a refusal or an account prints it: each C0 or C1 control as `\u{…}`,
 * since a terminal acts on it (ESC and U+009B start a sequence, a newline starts a line the tool never wrote). DEL is
 * left as it is: it starts no sequence, and JSON.stringify, which names a character a reader refuses, leaves it so too.
 */
const printedText = (text) => text.replace(/[\u0000-\u001f\u0080-\u009f]/g, char => `\\u{${char.charCodeAt(0).toString(16)}}`);
/**
 * The tail of what a tool wrote, as a refusal, an account or a message prints it: its line breaks (a line feed, or a
 * carriage return right before one, as Windows ends a line) and tabs as they are, so a compiler's lines stay lines, and
 * every other C0 or C1 control as `\u{…}`, as printedText writes it, since a terminal acts on it (ESC and U+009B start a
 * sequence, any other carriage return writes over a line). DEL is left as it is, as printedText leaves it.
 */
const printedTail = (text) => text.replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u0080-\u009f]|\r(?!\n)/g, char => `\\u{${char.charCodeAt(0).toString(16)}}`);
return { printedPath, printedText, printedTail };
})();

// shell-words.ts
const module_shell_words = (() => {
/**
 * How `pdd-kit tool env` writes a path or a value so a shell reads it back unchanged, proved with LemmaScript.
 *
 * Each runtime function is a loop over the text's characters. The readers below are the specification: what a POSIX
 * shell and what PowerShell make of the words these functions write. The readers run only in this file's proofs and
 * tests.
 */
/**
 * What a POSIX shell reads from `word`, starting at index `i`, as quote removal does: `'…'` keeps every character
 * inside it, `\c` outside quotes is the character `c` (but a backslash before a newline joins lines instead), `:` is
 * itself, and `"$PATH"` is the value `path` of PATH. `state` is 0 outside quotes, 1 inside single quotes and 2 after a
 * backslash; `acc` is what was read before `i`. It fails (`ok` false) for anything else: an unquoted space, `$`, `~`
 * or any other character a shell might expand or split, and a word that ends inside quotes or after a backslash.
 */
//@ pure
function readShFrom(word, i, state, acc, path) {
    //@ type i nat
    //@ decreases word.length - i
    if (i >= word.length)
        return state === 0 ? { ok: true, text: acc } : { ok: false, text: "" };
    const c = word.slice(i, i + 1);
    if (state === 1) {
        if (c === "'")
            return readShFrom(word, i + 1, 0, acc, path);
        return readShFrom(word, i + 1, 1, acc + c, path);
    }
    if (state === 2) {
        if (c === "\n")
            return { ok: false, text: "" };
        return readShFrom(word, i + 1, 0, acc + c, path);
    }
    if (c === "'")
        return readShFrom(word, i + 1, 1, acc, path);
    if (c === "\\")
        return readShFrom(word, i + 1, 2, acc, path);
    if (c === ":")
        return readShFrom(word, i + 1, 0, acc + ":", path);
    if (word.slice(i, i + 7) === "\"$PATH\"")
        return readShFrom(word, i + 7, 0, acc + path, path);
    return { ok: false, text: "" };
}
/** What a POSIX shell reads from the whole of `word`, with `path` the value of PATH. */
//@ pure
function readShWord(word, path) {
    // Note: a call is the reader itself, which the spot functions below rely on.
    //@ ensures \result === readShWord(word, path)
    return readShFrom(word, 0, 0, "", path);
}
/** The value an sh line `export PATH=…` gives PATH, when the shell's PATH was `path`. */
//@ pure
function readShPathLine(line, path) {
    // Note: a call is the reader itself, which the spot functions below rely on.
    //@ ensures \result === readShPathLine(line, path)
    if (line.slice(0, 12) !== "export PATH=")
        return { ok: false, text: "" };
    return readShFrom(line, 12, 0, "", path);
}
/** PowerShell reads ‘ ’ ‚ ‛ as single quotes too. */
//@ pure
function isPowershellQuote(c) {
    // Note: the call is the function itself, which the quoting loop's proof relies on.
    //@ ensures \result === isPowershellQuote(c)
    return c === "'" || c === "‘" || c === "’" || c === "‚" || c === "‛";
}
/**
 * What PowerShell makes of the expression `expr` from index `i`: single-quoted strings, where two quotes in a row are
 * the second of them, `[IO.Path]::PathSeparator` (the value `separator`) and `$env:PATH` (the value `path`), joined by
 * ` + `. `state` is 0 where a term starts, 1 inside a string and 2 after a term; `acc` is the value so far. It fails
 * (`ok` false) for anything else, and for an expression that doesn't end after a term.
 */
//@ pure
function readPowershellFrom(expr, i, state, acc, separator, path) {
    //@ type i nat
    //@ decreases expr.length - i
    if (i >= expr.length)
        return state === 2 ? { ok: true, text: acc } : { ok: false, text: "" };
    const c = expr.slice(i, i + 1);
    if (state === 1) {
        if (isPowershellQuote(c)) {
            const next = expr.slice(i + 1, i + 2);
            if (isPowershellQuote(next))
                return readPowershellFrom(expr, i + 2, 1, acc + next, separator, path);
            return readPowershellFrom(expr, i + 1, 2, acc, separator, path);
        }
        return readPowershellFrom(expr, i + 1, 1, acc + c, separator, path);
    }
    if (state === 2) {
        if (expr.slice(i, i + 3) === " + ")
            return readPowershellFrom(expr, i + 3, 0, acc, separator, path);
        return { ok: false, text: "" };
    }
    if (isPowershellQuote(c))
        return readPowershellFrom(expr, i + 1, 1, acc, separator, path);
    if (expr.slice(i, i + 24) === "[IO.Path]::PathSeparator")
        return readPowershellFrom(expr, i + 24, 2, acc + separator, separator, path);
    if (expr.slice(i, i + 9) === "$env:PATH")
        return readPowershellFrom(expr, i + 9, 2, acc + path, separator, path);
    return { ok: false, text: "" };
}
/** What PowerShell makes of the whole of `expr`. */
//@ pure
function readPowershellExpression(expr, separator, path) {
    // Note: a call is the reader itself, which the spot functions below rely on.
    //@ ensures \result === readPowershellExpression(expr, separator, path)
    return readPowershellFrom(expr, 0, 0, "", separator, path);
}
/** The value a PowerShell line `$env:PATH = …` gives PATH, when the path separator is `separator` and PATH was `path`. */
//@ pure
function readPowershellPathLine(line, separator, path) {
    // Note: a call is the reader itself, which the spot functions below rely on.
    //@ ensures \result === readPowershellPathLine(line, separator, path)
    if (line.slice(0, 12) !== "$env:PATH = ")
        return { ok: false, text: "" };
    return readPowershellFrom(line, 12, 0, "", separator, path);
}
/** The inside of `text`'s first `n` characters as sh quoting writes them: each `'` as `'\''`. */
//@ pure
function shQuotedPrefix(text, n) {
    //@ type n nat
    //@ decreases n
    if (n === 0)
        return "";
    const c = text.slice(n - 1, n);
    return shQuotedPrefix(text, n - 1) + (c === "'" ? "'\\''" : c);
}
/** The inside of `text`'s first `n` characters as PowerShell quoting writes them: each quote twice. */
//@ pure
function powershellQuotedPrefix(text, n) {
    //@ type n nat
    //@ decreases n
    if (n === 0)
        return "";
    const c = text.slice(n - 1, n);
    return powershellQuotedPrefix(text, n - 1) + (isPowershellQuote(c) ? c + c : c);
}
/** The first `k` folders of an sh PATH line, after `export PATH=`, as `shPathLine` writes them. */
//@ pure
function shPathPrefix(folders, k) {
    //@ type k nat
    //@ decreases k
    if (k === 0)
        return "export PATH=";
    const folder = k <= folders.length ? folders[k - 1] : "";
    return shPathPrefix(folders, k - 1) + (k > 1 ? ":" : "") + "'" + shQuotedPrefix(folder, folder.length) + "'";
}
/** The first `k` folders of a PowerShell PATH line, after `$env:PATH = `, as `powershellPathLine` writes them. */
//@ pure
function powershellPathPrefix(folders, k) {
    //@ type k nat
    //@ decreases k
    if (k === 0)
        return "$env:PATH = ";
    const folder = k <= folders.length ? folders[k - 1] : "";
    return powershellPathPrefix(folders, k - 1) + "'" + powershellQuotedPrefix(folder, folder.length) + "' + [IO.Path]::PathSeparator + ";
}
/** `text` as one sh word: inside single quotes, with each `'` written as `'\''`. */
function shQuote(text) {
    //@ type i nat
    // The sh quoting turns each path or value into one sh word that sh reads back as exactly that text
    //@ ensures forall(p: string, readShWord(\result, p).ok && readShWord(\result, p).text === text)
    // Note: the exact word, which the PATH line's proof builds on.
    //@ ensures \result === "'" + shQuotedPrefix(text, text.length) + "'"
    let out = "'";
    let i = 0;
    while (i < text.length) {
        //@ invariant i <= text.length
        //@ invariant out === "'" + shQuotedPrefix(text, i)
        //@ decreases text.length - i
        const c = text.slice(i, i + 1);
        if (c === "'")
            out = out + "'\\''";
        else
            out = out + c;
        i = i + 1;
    }
    return out + "'";
}
/** `text` as one PowerShell string: inside single quotes, with each quote written twice. */
function powershellQuote(text) {
    //@ type i nat
    // The PowerShell quoting turns each path or value into one string that PowerShell reads back as exactly that text
    //@ ensures forall(s: string, forall(p: string, readPowershellExpression(\result, s, p).ok && readPowershellExpression(\result, s, p).text === text))
    // Note: the exact string, which the PATH line's proof builds on.
    //@ ensures \result === "'" + powershellQuotedPrefix(text, text.length) + "'"
    let out = "'";
    let i = 0;
    while (i < text.length) {
        //@ invariant i <= text.length
        //@ invariant out === "'" + powershellQuotedPrefix(text, i)
        //@ decreases text.length - i
        const c = text.slice(i, i + 1);
        if (isPowershellQuote(c))
            out = out + c + c;
        else
            out = out + c;
        i = i + 1;
    }
    return out + "'";
}
/** The sh line that puts `folders` first on PATH, in order, before the PATH the shell had. */
function shPathLine(folders) {
    //@ type k nat
    //@ requires folders.length > 0
    // The PATH line puts the given folders first, in order, and keeps the PATH the shell had after them
    //@ ensures forall(p: string, readShPathLine(\result, p).ok && readShPathLine(\result, p).text === folders.join(":") + ":" + p)
    let out = "export PATH=";
    let k = 0;
    while (k < folders.length) {
        //@ invariant k <= folders.length
        //@ invariant out === shPathPrefix(folders, k)
        //@ decreases folders.length - k
        if (k > 0)
            out = out + ":";
        out = out + shQuote(folders[k]);
        k = k + 1;
    }
    return out + ":\"$PATH\"";
}
/** The PowerShell line that puts `folders` first on PATH, in order, before the PATH the shell had. */
function powershellPathLine(folders) {
    //@ type k nat
    //@ requires folders.length > 0
    // The PATH line puts the given folders first, in order, and keeps the PATH the shell had after them
    //@ ensures forall(s: string, forall(p: string, readPowershellPathLine(\result, s, p).ok && readPowershellPathLine(\result, s, p).text === folders.join(s) + s + p))
    let out = "$env:PATH = ";
    let k = 0;
    while (k < folders.length) {
        //@ invariant k <= folders.length
        //@ invariant out === powershellPathPrefix(folders, k)
        //@ decreases folders.length - k
        out = out + powershellQuote(folders[k]) + " + [IO.Path]::PathSeparator + ";
        k = k + 1;
    }
    return out + "$env:PATH";
}
// The spot functions: exact answers, each proved from the contracts above alone, and each run by shell-words.test.ts.
// They sit here, beside the helpers their contracts name: lsc 0.6.6 writes an imported function's contract into another
// module with those helpers unqualified and without their module, so a spot in shell-words.test.ts can't build.
// pdd_spot: an apostrophe ends the quotes, adds an escaped apostrophe and starts them again.
//@ ensures \result === "'it'\\''s'"
function spotShQuoteApostrophe() {
    return shQuote("it's");
}
// pdd_spot: an empty value is still one word, two quotes.
//@ ensures \result === "''"
function spotShQuoteEmpty() {
    return shQuote("");
}
// pdd_spot: a right single quotation mark, which PowerShell reads as a quote, is written twice.
//@ ensures \result === "'a’’b'"
function spotPowershellQuoteSmartQuote() {
    return powershellQuote("a’b");
}
// pdd_spot: sh reads the PATH line as the folders first, in order, then the PATH it had.
//@ ensures \result === "/a b:/c:/usr/bin"
function spotShPathLineOrder() {
    const line = shPathLine(["/a b", "/c"]);
    const reading = readShPathLine(line, "/usr/bin");
    return reading.ok ? reading.text : "refused";
}
// pdd_spot: PowerShell reads its PATH line as the folders first, in order, each followed by the separator, then the PATH it had.
//@ ensures \result === "C:/a;D:/b;C:/Windows"
function spotPowershellPathLineOrder() {
    const line = powershellPathLine(["C:/a", "D:/b"]);
    const reading = readPowershellPathLine(line, ";", "C:/Windows");
    return reading.ok ? reading.text : "refused";
}
// pdd_spot: sh reads a quoted value with an apostrophe and a space back exactly.
//@ ensures \result === "a'b c"
function spotShQuoteRoundTrip() {
    const word = shQuote("a'b c");
    const reading = readShWord(word, "/p");
    return reading.ok ? reading.text : "refused";
}
// pdd_spot: PowerShell reads a quoted value with smart quotes back exactly.
//@ ensures \result === "O‘Neil’s"
function spotPowershellQuoteRoundTrip() {
    const word = powershellQuote("O‘Neil’s");
    const reading = readPowershellExpression(word, ";", "C:/x");
    return reading.ok ? reading.text : "refused";
}
// pdd_spot: one folder is enough for an sh PATH line.
//@ ensures \result === "/x:/usr/bin"
function spotShPathLineOneFolder() {
    const line = shPathLine(["/x"]);
    const reading = readShPathLine(line, "/usr/bin");
    return reading.ok ? reading.text : "refused";
}
// pdd_spot: one folder is enough for a PowerShell PATH line.
//@ ensures \result === "C:/x;C:/Windows"
function spotPowershellPathLineOneFolder() {
    const line = powershellPathLine(["C:/x"]);
    const reading = readPowershellPathLine(line, ";", "C:/Windows");
    return reading.ok ? reading.text : "refused";
}
// pdd_spot: the sh reader refuses an unquoted space, which a shell would split on.
//@ ensures \result === false
function spotShReaderRefusesSpace() {
    return readShWord("a b", "").ok;
}
// pdd_spot: the sh PATH line reader refuses a line that sets another variable.
//@ ensures \result === false
function spotShPathLineReaderRefusesOtherLine() {
    return readShPathLine("export PATHS='/x'", "/usr/bin").ok;
}
// pdd_spot: the PowerShell PATH line reader refuses a line that sets another variable.
//@ ensures \result === false
function spotPowershellPathLineReaderRefusesOtherLine() {
    return readPowershellPathLine("$env:PATHS = '/x'", ";", "C:/Windows").ok;
}
// pdd_spot: the sh reader reads a quoted word, a colon and "$PATH" as the shell does.
//@ ensures \result === "x:/p"
function spotShReaderPath() {
    return readShWord("'x':\"$PATH\"", "/p").text;
}
return { readShFrom, readShWord, readShPathLine, isPowershellQuote, readPowershellFrom, readPowershellExpression, readPowershellPathLine, shQuotedPrefix, powershellQuotedPrefix, shPathPrefix, powershellPathPrefix, shQuote, powershellQuote, shPathLine, powershellPathLine, spotShQuoteApostrophe, spotShQuoteEmpty, spotPowershellQuoteSmartQuote, spotShPathLineOrder, spotPowershellPathLineOrder, spotShQuoteRoundTrip, spotPowershellQuoteRoundTrip, spotShPathLineOneFolder, spotPowershellPathLineOneFolder, spotShReaderRefusesSpace, spotShPathLineReaderRefusesOtherLine, spotPowershellPathLineReaderRefusesOtherLine, spotShReaderPath };
})();

// platform-rules.ts
const module_backends_verus_platform_rules = (() => {
/**
 * The rules system.ts applies to name a machine's platform and to choose a pinned tool's build for it, apart from asking
 * the machine, which Node's report and the sh lines in system.ts do: the name a platform gets, the one of a pin's builds
 * that runs here, the `case` patterns a platform's row of an install's sh guard takes, and how a person reads a
 * platform's name. It lives in verus/ because the Verus part of trust-gate.mjs is built from that folder's modules
 * alone, and both system.ts and verus/system.ts call it.
 */
/** A platform as pdd-kit names it: Node's `<platform>-<arch>`, with `-musl` after it when the C library is musl. */
function platformName(platform, arch, musl) {
    // The platform rule names a machine by its os and arch, with -musl after them exactly when its C library is musl
    //@ ensures musl ==> \result === platform + "-" + arch + "-musl"
    //@ ensures !musl ==> \result === platform + "-" + arch
    if (musl)
        return platform + "-" + arch + "-musl";
    return platform + "-" + arch;
}
/**
 * The one of `platforms`, a pin's builds, whose build runs on `here`: `here` itself, else, on Windows on ARM64,
 * win32-x64, whose build it runs emulated.
 */
function buildFor(platforms, here) {
    // The build rule takes a pin's build only when it is named exactly for this machine, or win32-x64 for an ARM64 Windows, which runs it emulated, so a musl machine never gets a glibc build
    //@ ensures \result.found <==> ((here in platforms) || (here === "win32-arm64" && ("win32-x64" in platforms)))
    //@ ensures (here in platforms) ==> \result.build === here
    //@ ensures \result.found ==> (\result.build === here || (here === "win32-arm64" && \result.build === "win32-x64"))
    //@ ensures \result.found ==> (\result.build in platforms)
    //@ ensures !\result.found ==> \result.build === ""
    if (platforms.includes(here))
        return { found: true, build: here };
    if (here === "win32-arm64" && platforms.includes("win32-x64"))
        return { found: true, build: "win32-x64" };
    return { found: false, build: "" };
}
/**
 * The row of `platform`, whose machines' `$system` matches `patterns`, among the rows of `platforms`, a pin's builds:
 * there only when `platforms` has `platform`, and win32-x64's takes an ARM64 Windows too, by `arm64Patterns`, when
 * `platforms` has no win32-arm64 build, as {@link buildFor} takes win32-x64's build for it.
 */
function rowFor(platform, patterns, arm64Patterns, platforms) {
    // The install's machine check has a platform's row only when the pin has that platform's build, and an ARM64 Windows joins the win32-x64 row only when the pin has no win32-arm64 build
    //@ ensures \result.listed <==> (platform in platforms)
    //@ ensures !\result.listed ==> \result.patterns === ""
    //@ ensures (platform in platforms) && platform === "win32-x64" && !("win32-arm64" in platforms) ==> \result.patterns === arm64Patterns + " | " + patterns
    //@ ensures (platform in platforms) && (platform !== "win32-x64" || ("win32-arm64" in platforms)) ==> \result.patterns === patterns
    if (!platforms.includes(platform))
        return { listed: false, patterns: "" };
    if (platform === "win32-x64" && !platforms.includes("win32-arm64"))
        return { listed: true, patterns: arm64Patterns + " | " + patterns };
    return { listed: true, patterns: patterns };
}
/** `platform` as a person reads it: a Linux platform named without `-musl`, `linux-<arch>`, is named a glibc one. */
function platformLabel(platform) {
    // A Linux platform named with no C library reads as a glibc one, and every other platform reads as its own name
    //@ ensures platform.slice(0, 6) === "linux-" && platform.length > 6 && platform.slice(6, platform.length).indexOf("-") < 0 ==> \result === platform + " with glibc"
    //@ ensures !(platform.slice(0, 6) === "linux-" && platform.length > 6 && platform.slice(6, platform.length).indexOf("-") < 0) ==> \result === platform
    if (platform.slice(0, 6) === "linux-" && platform.length > 6 && platform.slice(6, platform.length).indexOf("-") < 0)
        return platform + " with glibc";
    return platform;
}
return { platformName, buildFor, rowFor, platformLabel };
})();

// system.ts
const module_backends_verus_system = (() => {
const { buildFor, platformLabel, platformName, rowFor } = module_backends_verus_platform_rules;
/**
 * The machine a tool's install runs on, as pdd-kit names it to choose the tool's build: Node's `<platform>-<arch>`
 * (`linux-x64`, `darwin-arm64`, `win32-x64`, ...), with `-musl` after it on a Linux whose C library is musl, such as
 * Alpine Linux (`linux-x64-musl`). A Linux build named without `-musl` is a glibc one, which doesn't run on musl. Node
 * and the sh lines of an install tell musl apart by asking the C library, never by `uname`, which names a musl Linux as
 * it names a glibc one. A pin lists its builds by these names, so a build it gains for musl is installed with no other
 * change. This module is ../system.ts as it is, kept here because trust-gate.mjs's Verus body is built from this
 * folder's modules alone; verus-environment.test.ts holds the two the same.
 */
let muslHost;
/** Whether this process runs on a Linux whose C library is musl: Node's own report of the process names no glibc. */
function onMusl() {
    if (process.platform !== "linux")
        return false;
    muslHost ??= !process.report.getReport().header?.glibcVersionRuntime;
    return muslHost;
}
/**
 * A platform as pdd-kit names it (see the module), for `platform` and `arch` as Node names them; with `-musl` when this
 * process runs on a musl Linux and `platform` is Linux.
 */
const hostPlatform = (platform = process.platform, arch = process.arch, musl = platform === "linux" && onMusl()) => platformName(platform, arch, musl);
/**
 * The sh line that defines `system_program` and `system_run`, for a script that runs the system's own programs, never
 * one PATH names. `system_program NAME` prints the file NAME in the system's default PATH by its absolute path, and
 * fails when no folder there holds one. The folders are the ones `getconf PATH` prints, with getconf run as
 * /usr/bin/getconf or /bin/getconf, or else /usr/bin and /bin; an entry that isn't absolute is skipped. `system_run NAME
 * ARGS…` runs that file with ARGS, or says there is none and returns 127. Neither reads the caller's PATH or the folder
 * the script runs in, and the file runs by its path, so no function, alias, builtin or remembered path of that name
 * stands in for it. They use only what Bash 3.2, Bash 5, dash and zsh read alike: `[`, `printf`, `case` and `${x%%:*}`.
 * They replace `command -p`. Bash 3.2, which is macOS's /bin/sh, answers `command -p -v` before it switches to the
 * default PATH (bash-3.2/builtins/command.def), so it names the caller's PATH's file. When it runs a program under
 * `command -p`, it keeps the paths it remembered from the caller's PATH.
 */
const systemProgramLine = `system_program() { (pdd_dirs=; for pdd_getconf in /usr/bin/getconf /bin/getconf; do if [ -x "$pdd_getconf" ]; then pdd_dirs="$("$pdd_getconf" PATH 2>/dev/null)" || pdd_dirs=; break; fi; done; [ -n "$pdd_dirs" ] || pdd_dirs=/usr/bin:/bin; pdd_rest="$pdd_dirs:"; while [ -n "$pdd_rest" ]; do pdd_dir="\${pdd_rest%%:*}"; pdd_rest="\${pdd_rest#*:}"; case "$pdd_dir" in /*) if [ -f "$pdd_dir/$1" ] && [ -x "$pdd_dir/$1" ]; then printf '%s\\n' "$pdd_dir/$1"; exit 0; fi ;; esac; done; exit 1); }; system_run() { pdd_program="$(system_program "$1")" || { printf '%s\\n' "there is no $1 in the system's folders, so it didn't run" >&2; return 127; }; shift; "$pdd_program" "$@"; }`;
/**
 * The sh line that sets `$system` to what `uname -s` and `uname -m` print, joined by a dash, with `-musl` after it on a
 * Linux whose C library is musl. musl's `ldd --version` prints its name on stderr and exits 1, so its words are read,
 * never its exit status; glibc's names GNU libc or GLIBC. With no ldd that says either, the dynamic loaders decide: a
 * musl one alone (`/lib/ld-musl-*.so.1`) is musl, glibc's alone (`ld-linux*.so.*` in /lib or /lib64) glibc, and both or
 * neither `-unknown-libc`, which no build is for, so an install stops rather than guess. `run` comes before each
 * program's name: `system_run `, the system's own, for {@link systemLine}, or nothing, for a script that runs every
 * program from PATH.
 */
const systemLineOf = (run) => `system="$(${run}uname -s)-$(${run}uname -m)"; case "$system" in Linux-*) case "$(${run}ldd --version 2>&1 || :)" in *musl*) system="$system-musl" ;; *GLIBC* | *"GNU libc"*) ;; *) libc=; for loader in /lib/ld-musl-*.so.1 /lib/ld-linux*.so.* /lib64/ld-linux*.so.*; do [ -e "$loader" ] || continue; case "$loader" in */ld-musl-*) libc="$libc musl" ;; *) libc="$libc glibc" ;; esac; done; case "$libc" in " musl") system="$system-musl" ;; *musl* | "") system="$system-unknown-libc" ;; esac ;; esac ;; esac`;
/** {@link systemLineOf} with the system's own uname and ldd ({@link systemProgramLine}'s `system_run`), never one PATH names. */
const systemLine = systemLineOf("system_run ");
/**
 * Each platform with the `case` patterns of `$system` (see systemLine) on its machines, in the order they are tried.
 * On Windows they are Git for Windows' or MSYS2's, whose `uname -s` reads like `MINGW64_NT-10.0-26100`. On an ARM64
 * Windows it runs as x86_64 and says so in `uname -m`, but `uname -s` ends in `-ARM64`, so ARM64 is tried first. Each
 * Linux platform is there twice: for glibc, and with `-musl` for musl.
 */
const systemPatterns = [
    ["linux-x64", "Linux-x86_64"],
    ["linux-arm64", "Linux-aarch64 | Linux-arm64"],
    ["darwin-arm64", "Darwin-arm64"],
    ["darwin-x64", "Darwin-x86_64"],
    ["win32-arm64", "MINGW*-ARM64-* | MSYS*-ARM64-* | MINGW*-aarch64 | MSYS*-aarch64"],
    ["win32-x64", "MINGW*-x86_64 | MSYS*-x86_64"],
].flatMap(([platform, patterns]) => platform.startsWith("linux-") ? [[platform, patterns], [`${platform}-musl`, patterns.split(" | ").map(pattern => `${pattern}-musl`).join(" | ")]] : [[platform, patterns]]);
/** `platforms`, as a person reads them: a Linux one without `-musl` is named a glibc one. */
const platformsText = (platforms) => platforms.map(platform => platformLabel(platform)).join(", ");
/**
 * The sh line, after systemLine, that stops an install before it downloads anything on a machine `what` has no build
 * for: `builds` are the names its pin gives its builds (platforms, or target triples), in the pin's order, and `rows`
 * the `case` patterns of `$system` each runs on, {@link patternsOf}'s for platforms. The message names every build.
 */
const buildGuardLine = (what, builds, rows = patternsOf(builds)) => `case "$system" in ${rows.length ? `${rows.map(([, patterns]) => patterns).join(" | ")}) ;; ` : ""}*) echo "${what} has no build for this machine ($system), so nothing was installed: pdd-kit installs it on ${platformsText(builds)}" >&2; exit 1 ;; esac`;
/**
 * {@link systemPatterns}, the rows of the platforms in `platforms` alone, such as those a pin has a build for. Windows on
 * ARM64 runs an x64 build emulated, so where `platforms` has win32-x64 and not win32-arm64, the win32-x64 row takes an
 * ARM64 Windows too, whether its shell reads the machine as ARM64 or as x86_64 (see buildHere).
 */
const patternsOf = (platforms) => systemPatterns.flatMap(([platform, patterns]) => {
    const row = rowFor(platform, patterns, systemPatterns.find(([other]) => other === "win32-arm64")[1], [...platforms]);
    return row.listed ? [[platform, row.patterns]] : [];
});
/**
 * The one of `platforms`, such as those a pin has a build for, whose build runs on `here`: `here` itself, else on Windows
 * on ARM64 win32-x64, whose build it runs emulated, as {@link patternsOf}'s rows take it; undefined when none does.
 */
const buildHere = (platforms, here = hostPlatform()) => {
    const pick = buildFor([...platforms], here);
    return pick.found ? pick.build : undefined;
};
return { hostPlatform, systemProgramLine, systemLineOf, systemLine, systemPatterns, platformsText, buildGuardLine, patternsOf, buildHere };
})();

// unzip-rules.ts
const module_backends_unzip_rules = (() => {
/**
 * The sh lines that find what unpacks a zip on this machine, for `unzipLine`: the system's own unzip where there is
 * one; else, under Git for Windows or MSYS2 (`MINGW*`, `MSYS*`), Windows' own tar.exe, a bsdtar that reads zips from
 * Windows 10 1803 on, named by its full path in System32 (`cygpath -u -S`) as curl.exe is. Git for Windows ships no
 * unzip since 2.56.1(2). They read `$system`, `uname -s` and `uname -m` joined by a dash, and the sh functions
 * `system_program` and `system_run` that system.ts's lines define, and set `unzip_program`, the system's unzip by its
 * absolute path or nothing, and `unzip_tar`. lean-kit's elan and Lean installs and the Verus install unpack their zips
 * this way.
 */
function findUnzipLines() {
    // The unzip finder is two sh lines that take the system's unzip from system_program, and look for Windows' tar.exe in System32 only under Git for Windows or MSYS2 when there is none
    //@ ensures \result.length === 2
    //@ ensures \result[0] === "unzip_program=\"$(system_program unzip)\" || unzip_program="
    //@ ensures \result[1] === "unzip_tar=; if [ -z \"$unzip_program\" ]; then case \"$system\" in MINGW* | MSYS*) unzip_tar=\"$(system_run cygpath -u -S)/tar.exe\"; [ -x \"$unzip_tar\" ] || unzip_tar= ;; esac; fi"
    return [
        `unzip_program="$(system_program unzip)" || unzip_program=`,
        `unzip_tar=; if [ -z "$unzip_program" ]; then case "$system" in MINGW* | MSYS*) unzip_tar="$(system_run cygpath -u -S)/tar.exe"; [ -x "$unzip_tar" ] || unzip_tar= ;; esac; fi`,
    ];
}
/**
 * The one sh command, after `findUnzipLines`, that unpacks the zip `zip` into the folder `into`, which it makes. Each
 * is a shell word the caller has already quoted, such as `"$work/verus.zip"`: the line holds each as it is spelled, and
 * quotes nothing itself. It runs the system's unzip by the path `findUnzipLines` found, or Windows' tar.exe by its full
 * path, on the paths cygpath converts. With neither it stops before unpacking anything: under Git for Windows saying
 * where each comes from, elsewhere to install unzip. That no entry lands outside `into` is the extractors' doing, not
 * this text's: unzip drops a path's `..` and bsdtar refuses an entry with one, which the Verus install's tests check on
 * real zips.
 */
function unzipLine(zip, into) {
    // The unzip line is the sh text that runs the unzip the finder found by its path, else Windows' tar.exe by its full path, else exits 1 saying why, with the caller's quoted words as spelled
    //@ ensures \result === "if [ -n \"$unzip_program\" ]; then \"$unzip_program\" -oq " + zip + " -d " + into + "; elif [ -n \"$unzip_tar\" ]; then system_run mkdir -p " + into + "; \"$unzip_tar\" -xf \"$(system_run cygpath -w " + zip + ")\" -C \"$(system_run cygpath -w " + into + ")\"; else case \"$system\" in MINGW* | MSYS*) echo \"there is no unzip in the system's folders, so nothing was installed: on Windows, Git for Windows 2.56.1(2) and later ship no unzip, and Windows 10 1803 and later have their own tar.exe in System32, which unpacks a zip\" ;; *) echo \"there is no unzip in the system's folders, so nothing was installed: install unzip with the system's package manager\" ;; esac >&2; exit 1; fi"
    return `if [ -n "$unzip_program" ]; then "$unzip_program" -oq ${zip} -d ${into}; elif [ -n "$unzip_tar" ]; then system_run mkdir -p ${into}; "$unzip_tar" -xf "$(system_run cygpath -w ${zip})" -C "$(system_run cygpath -w ${into})"; else case "$system" in MINGW* | MSYS*) echo "there is no unzip in the system's folders, so nothing was installed: on Windows, Git for Windows 2.56.1(2) and later ship no unzip, and Windows 10 1803 and later have their own tar.exe in System32, which unpacks a zip" ;; *) echo "there is no unzip in the system's folders, so nothing was installed: install unzip with the system's package manager" ;; esac >&2; exit 1; fi`;
}
return { findUnzipLines, unzipLine };
})();

// rust-text-rules.ts
const module_backends_verus_rust_text_rules = (() => {
/**
 * The rules for reading Rust source as rustc lexes it, as functions of plain values: which code points are a comment, a
 * string, byte-string, C-string or raw-string literal, or a char literal, and which are code; and, in masked code, which
 * bracket closes another, which line an offset is on, and which identifier ends at an offset. The caller passes the
 * source as its code points (what `Array.from` gives) and turns the spans back into offsets in the text.
 *
 * The functions marked "a rule" restate a loop as a recursive definition. The contracts use them; the caller never calls them.
 */
/** The code point at `i` of `chars`, or "" past its end. */
function charAt(chars, i) {
    //@ type i nat
    return i >= 0 && i < chars.length ? chars.slice(i, i + 1)[0] : "";
}
/** Whether `c` is one ASCII letter, digit or underscore. */
function isAsciiWordChar(c) {
    return c.length === 1 && (c >= "A" && c <= "Z" || c >= "a" && c <= "z" || c >= "0" && c <= "9" || c === "_");
}
/** Whether `c` is one ASCII hexadecimal digit. */
function isHexDigit(c) {
    return c.length === 1 && (c >= "0" && c <= "9" || c >= "a" && c <= "f" || c >= "A" && c <= "F");
}
/** A rule: how many newlines the first `n` code points of `chars` hold. */
function newlinesBefore(chars, n) {
    //@ type n nat
    //@ decreases n
    if (n === 0)
        return 0;
    return newlinesBefore(chars, n - 1) + (charAt(chars, n - 1) === "\n" ? 1 : 0);
}
/** How many of the next `max` code points from `j` are hexadecimal digits or `_` before one that isn't. */
function hexDigitsFrom(chars, j, max) {
    //@ type j nat
    //@ type max nat
    //@ decreases max
    if (max === 0)
        return 0;
    const c = charAt(chars, j);
    if (isHexDigit(c) || c === "_")
        return 1 + hexDigitsFrom(chars, j + 1, max - 1);
    return 0;
}
/**
 * How many code points the char literal starting at `at` takes, or 0 when none starts there: one code point, or one
 * escape, between quotes. An escape is `\u{…}` with at most 10 hexadecimal digits and underscores, `\x` with two
 * hexadecimal digits, or a backslash and any code point but a line break.
 */
function charLiteralLength(chars, at) {
    //@ type at nat
    if (charAt(chars, at) !== "'")
        return 0;
    const first = charAt(chars, at + 1);
    if (first === "\\") {
        const kind = charAt(chars, at + 2);
        if (kind === "u" && charAt(chars, at + 3) === "{") {
            const digits = hexDigitsFrom(chars, at + 4, 10);
            if (charAt(chars, at + 4 + digits) === "}" && charAt(chars, at + 5 + digits) === "'")
                return 6 + digits;
        }
        if (kind === "x" && isHexDigit(charAt(chars, at + 3)) && isHexDigit(charAt(chars, at + 4)) && charAt(chars, at + 5) === "'")
            return 6;
        if (kind !== "" && kind !== "\n" && kind !== "\r" && kind !== "\u2028" && kind !== "\u2029" && charAt(chars, at + 3) === "'")
            return 4;
        return 0;
    }
    if (first !== "" && first !== "'" && first !== "\n" && charAt(chars, at + 2) === "'")
        return 3;
    return 0;
}
/** Whether a comment opens at `i`: `/` and then `/` or `*`. */
function opensComment(chars, i) {
    //@ type i nat
    return charAt(chars, i) === "/" && (charAt(chars, i + 1) === "/" || charAt(chars, i + 1) === "*");
}
/** Whether the code point at `i` can be code: no quote is there, and no comment or char literal starts there. */
function startsNothing(chars, i) {
    //@ type i nat
    return charAt(chars, i) !== "\"" && !opensComment(chars, i) && charLiteralLength(chars, i) === 0;
}
/** A rule: the first newline from `end` on, or the source's end. */
function lineEndFrom(chars, end) {
    //@ type end nat
    //@ decreases chars.length - end
    if (end >= chars.length)
        return chars.length;
    if (charAt(chars, end) === "\n")
        return end;
    return lineEndFrom(chars, end + 1);
}
/** A rule: just past the `*` and `/` that bring a block comment `depth` deep back to 0, reading from `end`, or the source's end. */
function blockEndFrom(chars, end, depth) {
    //@ type end nat
    //@ type depth nat
    //@ decreases chars.length - end
    if (end >= chars.length)
        return chars.length;
    if (charAt(chars, end) === "/" && charAt(chars, end + 1) === "*")
        return blockEndFrom(chars, end + 2, depth + 1);
    if (charAt(chars, end) === "*" && charAt(chars, end + 1) === "/") {
        if (depth <= 1)
            return end + 2;
        return blockEndFrom(chars, end + 2, depth - 1);
    }
    return blockEndFrom(chars, end + 1, depth);
}
/** A rule: just past the first `quote` from `end` on that no backslash escapes, or the source's end. */
function closeQuoteFrom(chars, quote, end) {
    //@ type end nat
    //@ decreases chars.length - end
    if (end >= chars.length)
        return chars.length;
    if (charAt(chars, end) === quote)
        return end + 1;
    if (charAt(chars, end) === "\\")
        return closeQuoteFrom(chars, quote, end + 2);
    return closeQuoteFrom(chars, quote, end + 1);
}
/** A rule: how many `#`s follow one another from `p` on. */
function hashesFrom(chars, p) {
    //@ type p nat
    //@ decreases chars.length - p
    if (p >= chars.length || charAt(chars, p) !== "#")
        return 0;
    return 1 + hashesFrom(chars, p + 1);
}
/** A rule: whether the `n` code points from `from` on are all `#`. */
function allHashes(chars, from, n) {
    //@ type from nat
    //@ type n nat
    //@ decreases n
    if (n === 0)
        return true;
    return charAt(chars, from) === "#" && allHashes(chars, from + 1, n - 1);
}
/** A rule: just past the first `"` and `hashes` `#`s from `j` on, or the source's end. */
function rawCloseFrom(chars, j, hashes) {
    //@ type j nat
    //@ type hashes nat
    //@ decreases chars.length - j
    if (j >= chars.length)
        return chars.length;
    if (charAt(chars, j) === "\"" && allHashes(chars, j + 1, hashes))
        return j + 1 + hashes;
    return rawCloseFrom(chars, j + 1, hashes);
}
/** A rule: where the raw string's `#`s start when one starts at `at` (after `r`, `br` or `cr`), or 0 when none can. */
function rawPrefixEnd(chars, at) {
    //@ type at nat
    const c = charAt(chars, at);
    if (c === "r")
        return at + 1;
    if ((c === "b" || c === "c") && charAt(chars, at + 1) === "r")
        return at + 2;
    return 0;
}
/**
 * A rule: the end of the raw string starting at `at` (`r"…"`, `br#"…"#` or `cr#"…"#`, with any number of `#`s and its
 * opening quote within its first 260 code points), just past its closing quote and `#`s or the source's end, or 0 when none starts there.
 */
function rawEndRule(chars, at) {
    //@ type at nat
    const hashStart = rawPrefixEnd(chars, at);
    if (hashStart === 0)
        return 0;
    const hashes = hashesFrom(chars, hashStart);
    if (hashStart + hashes >= at + 260 || charAt(chars, hashStart + hashes) !== "\"")
        return 0;
    return rawCloseFrom(chars, hashStart + hashes + 1, hashes);
}
/** A rule: whether a byte string, C string or byte char starts at `at`: `b"`, `c"` or `b'`. */
function opensByteLiteral(chars, at) {
    //@ type at nat
    const c = charAt(chars, at);
    const next = charAt(chars, at + 1);
    return (c === "b" || c === "c") && next === "\"" || c === "b" && next === "'";
}
/** A rule: the comment or literal that starts at `at` as rustc lexes one, or an end of `at` when code starts there. */
function spanRule(chars, at) {
    //@ type at nat
    const c = charAt(chars, at);
    const next = charAt(chars, at + 1);
    if (c === "/" && next === "/")
        return { end: lineEndFrom(chars, at), comment: true, lineComment: true };
    if (c === "/" && next === "*")
        return { end: blockEndFrom(chars, at + 2, 1), comment: true, lineComment: false };
    if ((c === "r" || c === "b" || c === "c") && !(at > 0 && isAsciiWordChar(charAt(chars, at - 1)))) {
        const raw = rawEndRule(chars, at);
        if (raw > 0)
            return { end: raw, comment: false, lineComment: false };
        if (opensByteLiteral(chars, at))
            return { end: closeQuoteFrom(chars, charAt(chars, at + 1), at + 2), comment: false, lineComment: false };
        return { end: at, comment: false, lineComment: false };
    }
    if (c === "\"")
        return { end: closeQuoteFrom(chars, "\"", at + 1), comment: false, lineComment: false };
    if (c === "'")
        return { end: at + charLiteralLength(chars, at), comment: false, lineComment: false };
    return { end: at, comment: false, lineComment: false };
}
/** How many newlines `chars` holds from `from` up to `to`: none when `to` comes before `from`. */
function newlinesBetween(chars, from, to) {
    //@ type from nat
    //@ type to nat
    //@ type k nat
    //@ type count nat
    //@ ensures from <= to ==> \result + newlinesBefore(chars, from) === newlinesBefore(chars, to)
    //@ ensures to < from ==> \result === 0
    if (to < from)
        return 0;
    let count = 0;
    let k = from;
    while (k < to) {
        //@ invariant from <= k && k <= to
        //@ invariant count + newlinesBefore(chars, from) === newlinesBefore(chars, k)
        //@ decreases to - k
        if (charAt(chars, k) === "\n")
            count = count + 1;
        k = k + 1;
    }
    return count;
}
/** The end of the line comment that starts at `at`: the next newline, or the source's end. */
function lineCommentEnd(chars, at) {
    //@ type at nat
    //@ type end nat
    //@ ensures \result === lineEndFrom(chars, at)
    let end = at;
    while (end < chars.length && chars.slice(end, end + 1)[0] !== "\n") {
        //@ invariant at <= end
        //@ invariant lineEndFrom(chars, end) === lineEndFrom(chars, at)
        //@ decreases chars.length - end
        end = end + 1;
    }
    return end < chars.length ? end : chars.length;
}
/** Just past the `*` and `/` that close the block comment opening at `at`, block comments nesting, or the source's end. */
function blockCommentEnd(chars, at) {
    //@ type at nat
    //@ type end nat
    //@ type depth nat
    //@ ensures \result === blockEndFrom(chars, at + 2, 1)
    let depth = 1;
    let end = at + 2;
    let open = true;
    while (open && end < chars.length) {
        //@ invariant depth >= 1
        //@ invariant open ==> blockEndFrom(chars, end, depth) === blockEndFrom(chars, at + 2, 1)
        //@ invariant !open ==> end === blockEndFrom(chars, at + 2, 1)
        //@ decreases chars.length - end
        // Note: the next character is read before the tests, so lsc's Lean calls charAt on both sides of each && as the proof reads it.
        const next = charAt(chars, end + 1);
        if (chars.slice(end, end + 1)[0] === "/" && next === "*") {
            depth = depth + 1;
            end = end + 2;
        }
        else if (chars.slice(end, end + 1)[0] === "*" && next === "/") {
            end = end + 2;
            if (depth === 1)
                open = false;
            else
                depth = depth - 1;
        }
        else {
            end = end + 1;
        }
    }
    return open ? chars.length : end;
}
/** Just past the quote that closes the literal opening with the quote at `at`, honouring backslash escapes, or the source's end. */
function quotedEnd(chars, at) {
    //@ type at nat
    //@ type end nat
    //@ ensures \result === closeQuoteFrom(chars, charAt(chars, at), at + 1)
    const quote = charAt(chars, at);
    let end = at + 1;
    while (end < chars.length && chars.slice(end, end + 1)[0] !== quote) {
        //@ invariant closeQuoteFrom(chars, quote, end) === closeQuoteFrom(chars, quote, at + 1)
        //@ decreases chars.length + 1 - end
        end = chars.slice(end, end + 1)[0] === "\\" ? end + 2 : end + 1;
    }
    return end < chars.length ? end + 1 : chars.length;
}
/** Whether the `n` code points of `chars` from `from` are all `#`. */
function hashRun(chars, from, n) {
    //@ type from nat
    //@ type n nat
    //@ type k nat
    //@ ensures \result === allHashes(chars, from, n)
    let all = true;
    let k = 0;
    while (all && k < n) {
        //@ invariant k <= n
        //@ invariant allHashes(chars, from, n) === (all && allHashes(chars, from + k, n - k))
        //@ decreases n - k
        if (charAt(chars, from + k) !== "#")
            all = false;
        k = k + 1;
    }
    return all;
}
/** The end of the raw string starting at `at`, just past its closing quote and `#`s or the source's end, or 0 when none starts there. */
function rawStringEnd(chars, at) {
    //@ type at nat
    //@ type p nat
    //@ type hashes nat
    //@ type j nat
    //@ ensures \result === rawEndRule(chars, at)
    const hashStart = rawPrefixEnd(chars, at);
    if (hashStart === 0)
        return 0;
    let p = hashStart;
    let hashes = 0;
    while (p < chars.length && chars.slice(p, p + 1)[0] === "#") {
        //@ invariant hashStart <= p && p === hashStart + hashes
        //@ invariant hashesFrom(chars, hashStart) === hashes + hashesFrom(chars, p)
        //@ decreases chars.length - p
        p = p + 1;
        hashes = hashes + 1;
    }
    // Note: the quote is read before the test, so lsc's Lean calls charAt on both sides of the || as the proof reads it.
    const quote = charAt(chars, p);
    if (p >= at + 260 || quote !== "\"")
        return 0;
    let j = p + 1;
    let closed = false;
    while (!closed && j < chars.length) {
        //@ invariant closed ==> j + hashes === rawCloseFrom(chars, p + 1, hashes)
        //@ invariant !closed ==> rawCloseFrom(chars, j, hashes) === rawCloseFrom(chars, p + 1, hashes)
        //@ decreases chars.length - j
        // The run of #s is read only after a quote, so a long raw string costs one pass and not one per #.
        if (chars.slice(j, j + 1)[0] === "\"") {
            if (hashRun(chars, j + 1, hashes))
                closed = true;
        }
        j = j + 1;
    }
    return closed ? j + hashes : chars.length;
}
/** The comment or literal that starts at `at`, which follows code, read as rustc reads it; or an end of `at` when code starts there. */
function spanEndAt(chars, at) {
    //@ type at nat
    //@ ensures \result === spanRule(chars, at)
    const c = charAt(chars, at);
    const next = charAt(chars, at + 1);
    if (c === "/" && next === "/")
        return { end: lineCommentEnd(chars, at), comment: true, lineComment: true };
    if (c === "/" && next === "*")
        return { end: blockCommentEnd(chars, at), comment: true, lineComment: false };
    // Note: the character before is read before the test, so lsc's Lean calls isAsciiWordChar on both sides of the && as the proof reads it.
    const wordCharBefore = isAsciiWordChar(charAt(chars, at - 1));
    if ((c === "r" || c === "b" || c === "c") && !(at > 0 && wordCharBefore)) {
        const raw = rawStringEnd(chars, at);
        if (raw > 0)
            return { end: raw, comment: false, lineComment: false };
        if (opensByteLiteral(chars, at))
            return { end: quotedEnd(chars, at + 1), comment: false, lineComment: false };
        return { end: at, comment: false, lineComment: false };
    }
    if (c === "\"")
        return { end: quotedEnd(chars, at), comment: false, lineComment: false };
    if (c === "'")
        return { end: at + charLiteralLength(chars, at), comment: false, lineComment: false };
    return { end: at, comment: false, lineComment: false };
}
/**
 * Every comment and literal of Rust source `chars`, its code points, in order: line and block comments (block comments
 * nest), string, byte-string and C-string literals, raw strings and char literals, as rustc lexes them.
 */
function rustSpans(chars) {
    //@ type at nat
    //@ type line nat
    // The Rust lexing rule gives its comments and literals in order, each inside the source and none overlapping the next
    //@ ensures forall(k: nat, k < \result.length ==> \result[k].start < \result[k].end && \result[k].end <= chars.length)
    //@ ensures forall(k: nat, k + 1 < \result.length ==> \result[k].end <= \result[k + 1].start)
    // The Rust lexing rule leaves no quote, comment opener or char literal outside the comments and literals it finds
    //@ ensures forall(i: nat, i < chars.length && !exists(k: nat, k < \result.length && \result[k].start <= i && i < \result[k].end) ==> startsNothing(chars, i))
    // Each comment and literal the Rust lexing rule finds is the one the lexing rule reads where it starts, and it leaves as code only the points where none starts
    //@ ensures forall(i: nat, i < chars.length && !exists(k: nat, k < \result.length && \result[k].start <= i && i < \result[k].end) ==> spanRule(chars, i).end === i)
    //@ ensures forall(k: nat, k < \result.length ==> spanRule(chars, \result[k].start).end === \result[k].end && spanRule(chars, \result[k].start).comment === \result[k].comment && spanRule(chars, \result[k].start).lineComment === \result[k].lineComment)
    // Each comment and literal's line is one more than the number of newlines before it
    //@ ensures forall(k: nat, k < \result.length ==> \result[k].line === 1 + newlinesBefore(chars, \result[k].start))
    const spans = [];
    let line = 1;
    let at = 0;
    while (at < chars.length) {
        //@ invariant at <= chars.length
        //@ invariant line === 1 + newlinesBefore(chars, at)
        //@ invariant forall(k: nat, k < spans.length ==> spans[k].start < spans[k].end && spans[k].end <= at)
        //@ invariant forall(k: nat, k + 1 < spans.length ==> spans[k].end <= spans[k + 1].start)
        //@ invariant forall(i: nat, i < at && !exists(k: nat, k < spans.length && spans[k].start <= i && i < spans[k].end) ==> startsNothing(chars, i))
        //@ invariant forall(i: nat, i < at && !exists(k: nat, k < spans.length && spans[k].start <= i && i < spans[k].end) ==> spanRule(chars, i).end === i)
        //@ invariant forall(k: nat, k < spans.length ==> spanRule(chars, spans[k].start).end === spans[k].end && spanRule(chars, spans[k].start).comment === spans[k].comment && spanRule(chars, spans[k].start).lineComment === spans[k].lineComment)
        //@ invariant forall(k: nat, k < spans.length ==> spans[k].line === 1 + newlinesBefore(chars, spans[k].start))
        //@ decreases chars.length - at
        const span = spanEndAt(chars, at);
        if (span.end > at) {
            spans.push({ start: at, end: span.end, line, comment: span.comment, lineComment: span.lineComment });
            line = line + newlinesBetween(chars, at, span.end);
            at = span.end;
        }
        else {
            if (charAt(chars, at) === "\n")
                line = line + 1;
            at = at + 1;
        }
    }
    return spans;
}
/** Whether `c` opens a bracket: `(`, `[` or `{`. */
function opensBracket(c) {
    return c === "(" || c === "[" || c === "{";
}
/** Whether `c` closes a bracket: `)`, `]` or `}`. */
function closesBracket(c) {
    return c === ")" || c === "]" || c === "}";
}
/** The bracket depth of `code` from `from` up to `to`: one more for each opening bracket and one fewer for each closing one. */
function bracketDepth(code, from, to) {
    //@ type from nat
    //@ type to nat
    //@ decreases to
    if (to <= from)
        return 0;
    const c = code.slice(to - 1, to);
    return bracketDepth(code, from, to - 1) + (opensBracket(c) ? 1 : closesBracket(c) ? 0 - 1 : 0);
}
/** A rule: just past the first closing bracket from `at` on at which the brackets of `code` from `open` balance, or the code's end. */
function closeRule(code, open, at) {
    //@ type open nat
    //@ type at nat
    //@ decreases code.length - at
    if (at >= code.length)
        return code.length;
    if (closesBracket(code.slice(at, at + 1)) && bracketDepth(code, open, at + 1) === 0)
        return at + 1;
    return closeRule(code, open, at + 1);
}
/** The offset just past the bracket that closes the one at `open` in masked code, or the code's end. */
function closingBracket(code, open) {
    //@ type open nat
    //@ type at nat
    // The bracket rule ends just past the first closing bracket at which the brackets from the opening one balance, or at the code's end when none does
    //@ ensures \result === code.length || open < \result && \result <= code.length && closesBracket(code.slice(\result - 1, \result)) && bracketDepth(code, open, \result) === 0
    //@ ensures forall(m: nat, open < m && m <= code.length && m < \result && closesBracket(code.slice(m - 1, m)) ==> bracketDepth(code, open, m) !== 0)
    //@ ensures \result === closeRule(code, open, open)
    let depth = 0;
    let at = open;
    let found = false;
    while (!found && at < code.length) {
        //@ invariant open <= at && at <= code.length || at === open
        //@ invariant depth === bracketDepth(code, open, at)
        //@ invariant found ==> open < at && closesBracket(code.slice(at - 1, at)) && depth === 0
        //@ invariant !found && open < at && closesBracket(code.slice(at - 1, at)) ==> depth !== 0
        //@ invariant !found ==> closeRule(code, open, at) === closeRule(code, open, open)
        //@ invariant found ==> at === closeRule(code, open, open)
        //@ invariant forall(m: nat, open < m && m < at && closesBracket(code.slice(m - 1, m)) ==> bracketDepth(code, open, m) !== 0)
        //@ decreases code.length - at
        const c = code.slice(at, at + 1);
        if (opensBracket(c)) {
            depth = depth + 1;
        }
        else if (closesBracket(c)) {
            depth = depth - 1;
            if (depth === 0)
                found = true;
        }
        at = at + 1;
    }
    return found ? at : code.length;
}
/** How many newlines the first `n` characters of `text` hold: the contracts' measure of lines, never called at run time. */
function newlinesBeforeText(text, n) {
    //@ type n nat
    //@ decreases n
    if (n === 0)
        return 0;
    return newlinesBeforeText(text, n - 1) + (n <= text.length && text.slice(n - 1, n) === "\n" ? 1 : 0);
}
/** The line (1-based) of offset `at` of `text`. */
function lineOf(text, at) {
    //@ type at nat
    //@ type index nat
    //@ type line nat
    // The line rule gives an offset's line as one more than the number of newlines before it
    //@ ensures \result === 1 + newlinesBeforeText(text, at)
    let line = 1;
    let index = 0;
    while (index < at && index < text.length) {
        //@ invariant index <= at
        //@ invariant line === 1 + newlinesBeforeText(text, index)
        //@ decreases at - index
        if (text.slice(index, index + 1) === "\n")
            line = line + 1;
        index = index + 1;
    }
    return line;
}
/** The identifier of masked Rust `code` that ends just before offset `stop`, read backwards, or "" when none does. */
function wordBefore(code, stop) {
    //@ type stop nat
    //@ type start nat
    //@ requires stop <= code.length
    // The word rule reads back from an offset over ASCII letters, digits and underscores, and stops before the first character that isn't one
    //@ ensures exists(s: nat, s <= stop && \result === code.slice(s, stop) && forall(j: nat, s <= j && j < stop ==> isAsciiWordChar(code.slice(j, j + 1))) && (s === 0 || !isAsciiWordChar(code.slice(s - 1, s))))
    let start = stop;
    let more = true;
    while (more && start > 0) {
        //@ invariant start <= stop
        //@ invariant forall(j: nat, start <= j && j < stop ==> isAsciiWordChar(code.slice(j, j + 1)))
        //@ invariant !more ==> start > 0 && !isAsciiWordChar(code.slice(start - 1, start))
        //@ decreases start + (more ? 1 : 0)
        if (isAsciiWordChar(code.slice(start - 1, start)))
            start = start - 1;
        else
            more = false;
    }
    return code.slice(start, stop);
}
/** Whether `c` is one character JavaScript's `\s` matches: a JavaScript white space or line terminator. */
function isJsSpace(c) {
    return c === "\t" || c === "\n" || c === "\v" || c === "\f" || c === "\r" || c === " " || c === "\u00a0" || c === "\u1680" ||
        c.length === 1 && c >= "\u2000" && c <= "\u200a" || c === "\u2028" || c === "\u2029" || c === "\u202f" || c === "\u205f" ||
        c === "\u3000" || c === "\ufeff";
}
/** A rule: the first offset of `code` from `from` on that isn't a space as `\s` reads one, or `from` once past the code's end. */
function spacesFrom(code, from) {
    //@ type from nat
    //@ decreases code.length - from
    if (from >= code.length)
        return from;
    if (isJsSpace(code.slice(from, from + 1)))
        return spacesFrom(code, from + 1);
    return from;
}
/** The first offset of `code` from `from` on that isn't a space as JavaScript's `\s` reads one, or the code's end. */
function skipSpaces(code, from) {
    //@ type from nat
    //@ type at nat
    //@ ensures \result === spacesFrom(code, from)
    let at = from;
    let more = true;
    while (more && at < code.length) {
        //@ invariant from <= at
        //@ invariant spacesFrom(code, at) === spacesFrom(code, from)
        //@ invariant !more ==> at === spacesFrom(code, from)
        //@ decreases code.length - at + (more ? 1 : 0)
        if (isJsSpace(code.slice(at, at + 1)))
            at = at + 1;
        else
            more = false;
    }
    return at;
}
/** A rule: the offset of the `{` of a `verus!` macro whose name starts at `i` in masked code, as `\bverus\s*!\s*\{` reads one, or 0 when none starts there. */
function verusOpenRule(code, i) {
    //@ type i nat
    if (i > 0 && isAsciiWordChar(code.slice(i - 1, i)))
        return 0;
    if (code.slice(i, i + 5) !== "verus")
        return 0;
    const bang = spacesFrom(code, i + 5);
    if (code.slice(bang, bang + 1) !== "!")
        return 0;
    const brace = spacesFrom(code, bang + 1);
    return code.slice(brace, brace + 1) === "{" ? brace : 0;
}
/** The offset of the `{` of a `verus!` macro whose name starts at `i` in masked code, or 0 when none starts there. */
function verusOpenAt(code, i) {
    //@ type i nat
    //@ ensures \result === verusOpenRule(code, i)
    // Note: the character before is read before the test, so lsc's Lean calls isAsciiWordChar on both sides of the && as the proof reads it.
    const wordCharBefore = isAsciiWordChar(code.slice(i - 1, i));
    if (i > 0 && wordCharBefore)
        return 0;
    if (code.slice(i, i + 5) !== "verus")
        return 0;
    const bang = skipSpaces(code, i + 5);
    if (code.slice(bang, bang + 1) !== "!")
        return 0;
    const brace = skipSpaces(code, bang + 1);
    return code.slice(brace, brace + 1) === "{" ? brace : 0;
}
/** A rule: the offset of the `[` of an attribute whose `#` is at `i` in masked code, as `#\s*!?\s*\[` reads one, or 0 when none starts there. */
function attributeOpenRule(code, i) {
    //@ type i nat
    if (code.slice(i, i + 1) !== "#")
        return 0;
    const first = spacesFrom(code, i + 1);
    const bracket = code.slice(first, first + 1) === "!" ? spacesFrom(code, first + 1) : first;
    return code.slice(bracket, bracket + 1) === "[" ? bracket : 0;
}
/** The offset of the `[` of an attribute (`#[…]` or `#![…]`, spaces allowed after `#` and `!`) whose `#` is at `i` in masked code, or 0 when none starts there. */
function attributeOpenAt(code, i) {
    //@ type i nat
    //@ type bracket nat
    //@ ensures \result === attributeOpenRule(code, i)
    if (code.slice(i, i + 1) !== "#")
        return 0;
    let bracket = skipSpaces(code, i + 1);
    if (code.slice(bracket, bracket + 1) === "!")
        bracket = skipSpaces(code, bracket + 1);
    return code.slice(bracket, bracket + 1) === "[" ? bracket : 0;
}
/** Every `verus! { … }` body in masked code, as offsets, the braces included; a body inside an earlier one is part of it. */
function verusBlocks(code) {
    //@ type i nat
    // The verus block rule gives, in order, each verus! macro body that no earlier one holds, from its brace to the bracket that closes it, and every other such body lies inside one it gives
    //@ ensures forall(k: nat, k < \result.length ==> exists(n: nat, n < code.length && verusOpenRule(code, n) > 0 && verusOpenRule(code, n) === \result[k].start) && \result[k].end === closeRule(code, \result[k].start, \result[k].start))
    //@ ensures forall(k: nat, k + 1 < \result.length ==> \result[k].start < \result[k + 1].start)
    //@ ensures forall(k: nat, forall(j: nat, j < k && k < \result.length ==> !(\result[j].start <= \result[k].start && \result[k].start < \result[j].end)))
    //@ ensures forall(n: nat, n < code.length && verusOpenRule(code, n) > 0 ==> exists(k: nat, k < \result.length && \result[k].start <= verusOpenRule(code, n) && verusOpenRule(code, n) < \result[k].end))
    const blocks = [];
    let i = 0;
    while (i < code.length) {
        //@ invariant i <= code.length
        //@ invariant forall(k: nat, k < blocks.length ==> exists(n: nat, n < i && verusOpenRule(code, n) > 0 && verusOpenRule(code, n) === blocks[k].start) && blocks[k].end === closeRule(code, blocks[k].start, blocks[k].start))
        //@ invariant forall(k: nat, k + 1 < blocks.length ==> blocks[k].start < blocks[k + 1].start)
        //@ invariant forall(k: nat, forall(j: nat, j < k && k < blocks.length ==> !(blocks[j].start <= blocks[k].start && blocks[k].start < blocks[j].end)))
        //@ invariant forall(n: nat, n < i && verusOpenRule(code, n) > 0 ==> exists(k: nat, k < blocks.length && blocks[k].start <= verusOpenRule(code, n) && verusOpenRule(code, n) < blocks[k].end))
        //@ invariant forall(k: nat, forall(j: nat, j < k && k < blocks.length ==> blocks[j].end <= blocks[k].end))
        //@ decreases code.length - i
        const brace = verusOpenAt(code, i);
        // The bodies found so far are in order and apart, and each brace comes after their starts, so only the last can hold it.
        if (brace > 0 && (blocks.length === 0 || blocks[blocks.length - 1].end <= brace))
            blocks.push({ start: brace, end: closingBracket(code, brace) });
        i = i + 1;
    }
    return blocks;
}
/** Every outer and inner attribute in masked code, in order, the ones inside another included. */
function attributeRanges(code) {
    //@ type i nat
    // The attribute rule gives every attribute of masked code in order, each from its hash to the bracket that closes its own, and nothing else
    //@ ensures forall(k: nat, k < \result.length ==> \result[k].start < code.length && \result[k].open === attributeOpenRule(code, \result[k].start) && \result[k].open > 0 && \result[k].end === closeRule(code, \result[k].open, \result[k].open))
    //@ ensures forall(k: nat, k + 1 < \result.length ==> \result[k].start < \result[k + 1].start)
    //@ ensures forall(n: nat, n < code.length && attributeOpenRule(code, n) > 0 ==> exists(k: nat, k < \result.length && \result[k].start === n))
    const found = [];
    let i = 0;
    while (i < code.length) {
        //@ invariant i <= code.length
        //@ invariant forall(k: nat, k < found.length ==> found[k].start < i && found[k].open === attributeOpenRule(code, found[k].start) && found[k].open > 0 && found[k].end === closeRule(code, found[k].open, found[k].open))
        //@ invariant forall(k: nat, k + 1 < found.length ==> found[k].start < found[k + 1].start)
        //@ invariant forall(n: nat, n < i && attributeOpenRule(code, n) > 0 ==> exists(k: nat, k < found.length && found[k].start === n))
        //@ decreases code.length - i
        const bracket = attributeOpenAt(code, i);
        if (bracket > 0)
            found.push({ start: i, open: bracket, end: closingBracket(code, bracket) });
        i = i + 1;
    }
    return found;
}
// The spots sit here, beside the rules their contracts name: lsc writes an imported function's contract into the test
// module with those rules unqualified and without their module, so it can't build there.
// pdd_spot: a block comment holding another runs to the close that ends the outer one.
//@ ensures \result === 17
function spotNestedComment() {
    const span = spanEndAt(["/", "*", " ", "a", " ", "/", "*", " ", "b", " ", "*", "/", " ", "c", " ", "*", "/", " ", "d"], 0);
    return span.end;
}
// pdd_spot: a line comment stops before its newline.
//@ ensures \result === 4
function spotLineCommentEnd() {
    const span = spanEndAt(["/", "/", " ", "x", "\n", "y"], 0);
    return span.end;
}
// pdd_spot: a raw string with a hash runs past a plain quote inside it to the quote and hash that close it.
//@ ensures \result === 8
function spotRawStringHashes() {
    const span = spanEndAt(["r", "#", "\"", "a", "\"", "b", "\"", "#", " ", "z"], 0);
    return span.end;
}
// pdd_spot: a string runs past a quote escaped with a backslash.
//@ ensures \result === 6
function spotEscapedQuote() {
    const span = spanEndAt(["\"", "a", "\\", "\"", "b", "\"", " ", "c"], 0);
    return span.end;
}
// pdd_spot: one character between quotes is a char literal.
//@ ensures \result === 3
function spotCharLiteral() {
    const span = spanEndAt(["'", "a", "'", " ", "b"], 0);
    return span.end;
}
// pdd_spot: a quote and a name with no closing quote is a lifetime, which is code.
//@ ensures \result === 0
function spotLifetimeIsCode() {
    const span = spanEndAt(["'", "a", " ", "b"], 0);
    return span.end;
}
// pdd_spot: a Unicode escape between quotes is one char literal.
//@ ensures \result === 11
function spotUnicodeEscapeChar() {
    const span = spanEndAt(["'", "\\", "u", "{", "1", "F", "6", "0", "0", "}", "'", " ", "x"], 0);
    return span.end;
}
// pdd_spot: a hexadecimal escape between quotes is one char literal.
//@ ensures \result === 6
function spotHexEscapeChar() {
    const span = spanEndAt(["'", "\\", "x", "4", "1", "'", " "], 0);
    return span.end;
}
// pdd_spot: a byte raw string with a hash runs to its closing quote and hash.
//@ ensures \result === 7
function spotByteRawString() {
    const span = spanEndAt(["b", "r", "#", "\"", "x", "\"", "#", " "], 0);
    return span.end;
}
// pdd_spot: a C raw string with a hash runs to its closing quote and hash.
//@ ensures \result === 7
function spotCRawString() {
    const span = spanEndAt(["c", "r", "#", "\"", "x", "\"", "#"], 0);
    return span.end;
}
// pdd_spot: a C string runs from its c to its closing quote.
//@ ensures \result === 4
function spotCString() {
    const span = spanEndAt(["c", "\"", "x", "\"", " "], 0);
    return span.end;
}
// pdd_spot: a byte char runs from its b to its closing quote.
//@ ensures \result === 4
function spotByteChar() {
    const span = spanEndAt(["b", "'", "x", "'", " "], 0);
    return span.end;
}
// pdd_spot: an r that ends an identifier opens no raw string.
//@ ensures \result === 1
function spotIdentifierEndingInR() {
    const span = spanEndAt(["a", "r", "\"", "x", "\""], 1);
    return span.end;
}
// pdd_spot: a byte string runs from its b to its closing quote.
//@ ensures \result === 4
function spotByteString() {
    const span = spanEndAt(["b", "\"", "x", "\"", " ", "y"], 0);
    return span.end;
}
// pdd_spot: a string that never closes runs to the source's end.
//@ ensures \result === 4
function spotUnclosedString() {
    const span = spanEndAt(["\"", "a", "b", "c"], 0);
    return span.end;
}
// pdd_spot: code with no quote, comment or char literal has no comments or literals.
//@ ensures \result === 0
function spotPlainCodeNoSpans() {
    const found = rustSpans(["a", "b"]);
    return found.length;
}
// pdd_spot: a whole string is one literal, from its opening quote to just past its closing one.
//@ ensures \result === 3
function spotStringSpanEnd() {
    const spans = rustSpans(["\"", "a", "\""]);
    return spans.length === 1 ? spans[0].end : 0;
}
// pdd_spot: a string after a newline is one literal on the second line.
//@ ensures \result === 2
function spotStringOnSecondLine() {
    const spans = rustSpans(["\n", "\"", "a", "\""]);
    return spans.length === 1 ? spans[0].line : 0;
}
// pdd_spot: the bracket that closes a round one holding a square one is the last round one.
//@ ensures \result === 6
function spotClosingBracket() {
    return closingBracket("(a[b])c", 0);
}
// pdd_spot: a bracket that never closes runs to the code's end.
//@ ensures \result === 2
function spotUnclosedBracket() {
    return closingBracket("(a", 0);
}
// pdd_spot: an offset after two newlines is on the third line.
//@ ensures \result === 3
function spotThirdLine() {
    return lineOf("a\nb\nc", 4);
}
// pdd_spot: the identifier before a space is the word that ends there, without the words before it.
//@ ensures \result === "foo"
function spotWordBefore() {
    return wordBefore("let foo = 1", 7);
}
// pdd_spot: a digit is part of the identifier it ends.
//@ ensures \result === "a9"
function spotWordWithDigit() {
    return wordBefore("let a9 = 1", 6);
}
// pdd_spot: a verus! macro with a space before its brace opens at the brace.
//@ ensures \result === 7
function spotVerusOpen() {
    return verusOpenAt("verus! {", 0);
}
// pdd_spot: a tab and a newline are spaces around a verus! macro's bang.
//@ ensures \result === 8
function spotVerusOpenAcrossSpaces() {
    return verusOpenAt("verus\t!\n{", 0);
}
// pdd_spot: verus at the end of a longer identifier is no verus! macro.
//@ ensures \result === 0
function spotVerusInsideWord() {
    return verusOpenAt("xverus!{", 1);
}
// pdd_spot: an inner attribute with spaces after its hash and bang opens at its bracket.
//@ ensures \result === 4
function spotAttributeOpen() {
    return attributeOpenAt("# ! [x]", 0);
}
// pdd_spot: a verus! body inside another is part of the outer one.
//@ ensures \result === 1
function spotOuterBlockOnly() {
    const found = verusBlocks("verus!{ verus!{} }");
    return found.length;
}
// pdd_spot: an outer and an inner attribute are both attributes.
//@ ensures \result === 2
function spotTwoAttributes() {
    const found = attributeRanges("#[a] #![b]");
    return found.length;
}
// pdd_spot: the outer verus! body runs from its brace at 6 to just past the brace that closes it, at 18.
//@ ensures \result === [6, 18]
function spotOuterBlockRange() {
    const found = verusBlocks("verus!{ verus!{} }");
    return found.length === 1 ? [found[0].start, found[0].end] : [];
}
// pdd_spot: each attribute runs from its hash, through its own bracket, to just past the bracket that closes it.
//@ ensures \result === [0, 1, 4, 5, 7, 10]
function spotAttributeRanges() {
    const found = attributeRanges("#[a] #![b]");
    return found.length === 2 ? [found[0].start, found[0].open, found[0].end, found[1].start, found[1].open, found[1].end] : [];
}
// pdd_spot: the word characters are the ASCII letters, digits and underscore, and the characters either side of each range aren't.
//@ ensures \result === [true, true, true, true, true, true, true, false, false, false, false, false, false, false, false, false]
function spotAsciiWordChars() {
    return [isAsciiWordChar("A"), isAsciiWordChar("Z"), isAsciiWordChar("a"), isAsciiWordChar("z"), isAsciiWordChar("0"),
        isAsciiWordChar("9"), isAsciiWordChar("_"), isAsciiWordChar("@"), isAsciiWordChar("["), isAsciiWordChar("`"),
        isAsciiWordChar("{"), isAsciiWordChar("/"), isAsciiWordChar(":"), isAsciiWordChar("é"), isAsciiWordChar("ab"), isAsciiWordChar("")];
}
// pdd_spot: the hexadecimal digits are 0 to 9, a to f and A to F, and the characters either side of each range aren't.
//@ ensures \result === [true, true, true, true, true, true, false, false, false, false, false, false]
function spotHexDigits() {
    return [isHexDigit("0"), isHexDigit("9"), isHexDigit("a"), isHexDigit("f"), isHexDigit("A"), isHexDigit("F"), isHexDigit("g"),
        isHexDigit("G"), isHexDigit("@"), isHexDigit("`"), isHexDigit("/"), isHexDigit(":")];
}
// pdd_spot: a backslash before a line break, a line or paragraph separator included, starts no char literal; one before t does.
//@ ensures \result === [0, 0, 0, 0, 4]
function spotEscapedLineBreaks() {
    return [charLiteralLength(["'", "\\", "\u2028", "'"], 0), charLiteralLength(["'", "\\", "\u2029", "'"], 0),
        charLiteralLength(["'", "\\", "\n", "'"], 0), charLiteralLength(["'", "\\", "\r", "'"], 0), charLiteralLength(["'", "\\", "t", "'"], 0)];
}
// pdd_spot: a range that ends before it starts holds no newlines.
//@ ensures \result === 0
function spotNewlinesBetweenReversed() {
    return newlinesBetween(["\n", "\n"], 2, 0);
}
return { charAt, isAsciiWordChar, isHexDigit, newlinesBefore, hexDigitsFrom, charLiteralLength, opensComment, startsNothing, lineEndFrom, blockEndFrom, closeQuoteFrom, hashesFrom, allHashes, rawCloseFrom, rawPrefixEnd, rawEndRule, opensByteLiteral, spanRule, newlinesBetween, lineCommentEnd, blockCommentEnd, quotedEnd, hashRun, rawStringEnd, spanEndAt, rustSpans, opensBracket, closesBracket, bracketDepth, closeRule, closingBracket, newlinesBeforeText, lineOf, wordBefore, isJsSpace, spacesFrom, skipSpaces, verusOpenRule, verusOpenAt, attributeOpenRule, attributeOpenAt, verusBlocks, attributeRanges, spotNestedComment, spotLineCommentEnd, spotRawStringHashes, spotEscapedQuote, spotCharLiteral, spotLifetimeIsCode, spotUnicodeEscapeChar, spotHexEscapeChar, spotByteRawString, spotCRawString, spotCString, spotByteChar, spotIdentifierEndingInR, spotByteString, spotUnclosedString, spotPlainCodeNoSpans, spotStringSpanEnd, spotStringOnSecondLine, spotClosingBracket, spotUnclosedBracket, spotThirdLine, spotWordBefore, spotWordWithDigit, spotVerusOpen, spotVerusOpenAcrossSpaces, spotVerusInsideWord, spotAttributeOpen, spotOuterBlockOnly, spotTwoAttributes, spotOuterBlockRange, spotAttributeRanges, spotAsciiWordChars, spotHexDigits, spotEscapedLineBreaks, spotNewlinesBetweenReversed };
})();

// rusttext.ts
const module_backends_verus_rusttext = (() => {
const { attributeRanges, rustSpans, wordBefore } = module_backends_verus_rust_text_rules;
/**
 * Reading Rust source as rustc lexes it, enough for the checks that need to know where code, comments and strings are:
 * line and block comments (block comments nest), string, byte-string, C-string and raw-string literals (`r`, `br` and
 * `cr`) with any number of `#`s, and char literals as against lifetimes. Nothing here parses Rust; it only says which characters are code.
 */
/** `text` with every comment and literal blanked to spaces (newlines kept, so offsets and lines stay), the comments, and where each literal is. */
function maskRust(text) {
    const chars = Array.from(text);
    const offsets = [0];
    for (const char of chars)
        offsets.push(offsets[offsets.length - 1] + char.length);
    const out = text.split("");
    const comments = [];
    const literals = [];
    for (const span of rustSpans(chars)) {
        const start = offsets[span.start];
        const end = offsets[span.end];
        for (let at = start; at < end; at++)
            if (out[at] !== "\n")
                out[at] = " ";
        if (span.comment)
            comments.push({ start, end, line: span.line, lineComment: span.lineComment, text: text.slice(start, end) });
        else
            literals.push({ start, end });
    }
    return { code: out.join(""), comments, literals };
}
/** Each outer attribute in masked code (`#[…]`, spaces allowed after `#`), with its offsets and its text. */
function attributes(code) {
    return attributeRanges(code).map(attribute => ({ start: attribute.start, end: attribute.end, inner: code.slice(attribute.open + 1, attribute.end - 1) }));
}
/** The identifier of masked Rust `code` that ends at offset `end`, read backwards, or "" when none does. */
function wordEndingAt(code, end) {
    return end < 0 ? "" : wordBefore(code, Math.min(end + 1, code.length));
}
return { maskRust, attributes, wordEndingAt };
})();

// derive-rules.ts
const module_backends_verus_derive_rules = (() => {
/**
 * The rules the derive account reads rustc's record and a source's derives by, apart from the I/O and maps around them
 * so that they are proved with LemmaScript: where a derive's list opens and what each of its entries says, which
 * syntax context an impl's `automatically_derived` names, how a span and a local expansion read, which token a record's
 * comparison drops, which place lies around a stretch, and where an offset in a marked text came from. The proofs read
 * strings as Unicode characters and Node reads them as UTF-16 code units. The rules compare characters only with ASCII
 * or with one-character texts JavaScript's `\s` matches, all of them below U+FFFF. So on a well-formed string the two
 * readings find the same characters at the same character boundaries, each giving offsets in its own units: in
 * `😀 derive (X)` the `(` is at 10 in UTF-16 code units and at 9 in characters. The tests check lone surrogates in Node.
 * A syntax context and an expansion's number come back as their digits, which the caller reads with `Number` as
 * before; every other number is an offset, a length or an index, whole and below 2^53 where Node counts them exactly.
 */
/** Whether `c` is one character JavaScript's `\s` matches: a white space or a line terminator, all that `trim` removes. */
//@ pure
function isSpace(c) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isSpace(c)
    return c.length === 1 && " \t\n\v\f\r\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff".indexOf(c) >= 0;
}
/** Whether `c` is one ASCII letter, digit or `_`, a character `\w` matches. */
//@ pure
function isAsciiWordChar(c) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isAsciiWordChar(c)
    return c.length === 1 && "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_".indexOf(c) >= 0;
}
/** The value of `c` as a decimal digit, or -1 when it is none of 0 to 9. */
//@ pure
function digitOf(c) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === digitOf(c)
    if (c.length !== 1)
        return 0 - 1;
    return "0123456789".indexOf(c);
}
/** Where the spaces from `i` of `text` end: the first offset from `i` on that holds no space, or the length of `text`. */
//@ pure
function spacesEnd(text, i) {
    //@ type i nat
    //@ decreases text.length - i
    if (i >= text.length)
        return i;
    if (!isSpace(text.slice(i, i + 1)))
        return i;
    return spacesEnd(text, i + 1);
}
/** Where the digits from `i` of `text` end: the first offset from `i` on that holds no digit, or the length of `text`. */
//@ pure
function digitsEnd(text, i) {
    //@ type i nat
    //@ decreases text.length - i
    if (i >= text.length)
        return i;
    if (digitOf(text.slice(i, i + 1)) < 0)
        return i;
    return digitsEnd(text, i + 1);
}
/** The first offset from `i` that holds no space, read with a loop. */
function skipSpaces(text, i) {
    //@ type i nat
    //@ type pos nat
    // Note: the rule itself, read with a loop so that a long text can't exhaust the stack.
    //@ ensures \result === spacesEnd(text, i)
    let pos = i;
    let more = pos < text.length && isSpace(text.slice(pos, pos + 1));
    while (more) {
        //@ invariant spacesEnd(text, i) === spacesEnd(text, pos)
        //@ invariant more === (pos < text.length && isSpace(text.slice(pos, pos + 1)))
        //@ decreases text.length - pos
        pos = pos + 1;
        more = pos < text.length && isSpace(text.slice(pos, pos + 1));
    }
    return pos;
}
/** The first offset from `i` that holds no digit, read with a loop. */
function skipDigits(text, i) {
    //@ type i nat
    //@ type pos nat
    // Note: the rule itself, read with a loop so that a long text can't exhaust the stack.
    //@ ensures \result === digitsEnd(text, i)
    let pos = i;
    let more = pos < text.length && digitOf(text.slice(pos, pos + 1)) >= 0;
    while (more) {
        //@ invariant digitsEnd(text, i) === digitsEnd(text, pos)
        //@ invariant more === (pos < text.length && digitOf(text.slice(pos, pos + 1)) >= 0)
        //@ decreases text.length - pos
        pos = pos + 1;
        more = pos < text.length && digitOf(text.slice(pos, pos + 1)) >= 0;
    }
    return pos;
}
/** Whether the word `derive` starts at `i` of `text`, with no letter, digit or `_` right before or after it. */
//@ pure
function deriveWordAt(text, i) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === deriveWordAt(text, i)
    //@ type i nat
    return text.slice(i, i + 6) === "derive" && (i === 0 || !isAsciiWordChar(text.slice(i - 1, i))) && !isAsciiWordChar(text.slice(i + 6, i + 7));
}
/** Where the list of a `derive` at `at` of masked Rust `text` opens: the `(` after the word and any spaces, or -1. */
function deriveListOpen(text, at) {
    //@ type at nat
    // A derive's list opens at the ( right after the word derive and any spaces, where no letter, digit or _ touches the word
    //@ ensures deriveWordAt(text, at) && text.slice(spacesEnd(text, at + 6), spacesEnd(text, at + 6) + 1) === "(" ==> \result === spacesEnd(text, at + 6)
    //@ ensures !(deriveWordAt(text, at) && text.slice(spacesEnd(text, at + 6), spacesEnd(text, at + 6) + 1) === "(") ==> \result === 0 - 1
    if (!deriveWordAt(text, at))
        return 0 - 1;
    const paren = skipSpaces(text, at + 6);
    if (text.slice(paren, paren + 1) !== "(")
        return 0 - 1;
    return paren;
}
/** The characters of `text` from `from` to `to` that aren't spaces, in order. */
//@ pure
function withoutSpaces(text, from, to) {
    //@ type from nat
    //@ type to nat
    //@ decreases to
    if (to <= from)
        return "";
    const c = text.slice(to - 1, to);
    if (isSpace(c))
        return withoutSpaces(text, from, to - 1);
    return withoutSpaces(text, from, to - 1) + c;
}
/** The first offset from `i` before `to` that holds no space in `text`, or `to` when there is none. */
//@ pure
function firstNonSpace(text, i, to) {
    //@ type i nat
    //@ type to nat
    //@ decreases to - i
    if (i >= to)
        return i;
    if (!isSpace(text.slice(i, i + 1)))
        return i;
    return firstNonSpace(text, i + 1, to);
}
/** Where the spaces that end the stretch of `text` from `from` to `to` start: past its last character that isn't one. */
//@ pure
function spacesStart(text, from, to) {
    //@ type from nat
    //@ type to nat
    //@ decreases to
    if (to <= from)
        return to;
    if (!isSpace(text.slice(to - 1, to)))
        return to;
    return spacesStart(text, from, to - 1);
}
/** Where the last of `path`'s pieces starts, splitting it at `::` from the left as `split` does, looking from `i` with the piece that starts at `start`. */
//@ pure
function lastPieceFrom(path, i, start) {
    //@ type i nat
    //@ decreases path.length - i
    if (i >= path.length)
        return start;
    if (path.slice(i, i + 2) === "::")
        return lastPieceFrom(path, i + 2, i + 2);
    return lastPieceFrom(path, i + 1, start);
}
/**
 * The derive written from `from` to `to` of masked Rust `text`, between two commas of a `derive(…)` list or a comma and
 * the list's end: its path with the spaces left out, the piece of it after its last `::`, and where it starts and ends.
 * A stretch of spaces alone reads as an empty path.
 */
function entryAt(text, from, to) {
    //@ type from nat
    //@ type to nat
    //@ type pos nat
    //@ type start nat
    //@ type back nat
    //@ type i nat
    //@ requires from <= to
    // A derive's entry is its path with the spaces left out, the piece of it after its last ::, and where its first and last characters that aren't spaces are
    //@ ensures \result.path === withoutSpaces(text, from, to)
    //@ ensures \result.name === \result.path.slice(lastPieceFrom(\result.path, 0, 0), \result.path.length)
    //@ ensures \result.start === firstNonSpace(text, from, to)
    //@ ensures \result.end === spacesStart(text, from, to)
    let path = "";
    let pos = from;
    while (pos < to) {
        //@ invariant from <= pos && pos <= to
        //@ invariant path === withoutSpaces(text, from, pos)
        //@ decreases to - pos
        const c = text.slice(pos, pos + 1);
        if (!isSpace(c))
            path = path + c;
        pos = pos + 1;
    }
    let start = from;
    let more = start < to && isSpace(text.slice(start, start + 1));
    while (more) {
        //@ invariant firstNonSpace(text, from, to) === firstNonSpace(text, start, to)
        //@ invariant more === (start < to && isSpace(text.slice(start, start + 1)))
        //@ decreases to - start
        start = start + 1;
        more = start < to && isSpace(text.slice(start, start + 1));
    }
    let back = to;
    let less = back > from && isSpace(text.slice(back - 1, back));
    while (less && back > from) {
        //@ invariant spacesStart(text, from, to) === spacesStart(text, from, back)
        //@ invariant less === (back > from && isSpace(text.slice(back - 1, back)))
        //@ decreases back
        back = back - 1;
        less = back > from && isSpace(text.slice(back - 1, back));
    }
    let piece = 0;
    let i = 0;
    while (i < path.length) {
        //@ invariant lastPieceFrom(path, 0, 0) === lastPieceFrom(path, i, piece)
        //@ decreases path.length - i
        if (path.slice(i, i + 2) === "::") {
            piece = i + 2;
            i = i + 2;
        }
        else
            i = i + 1;
    }
    return { path: path, name: path.slice(piece, path.length), start: start, end: back };
}
/** Whether the word `automatically_derived` starts at `i` of `text`, with no letter, digit or `_` right before it. */
//@ pure
function derivedWordAt(text, i) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === derivedWordAt(text, i)
    //@ type i nat
    return text.slice(i, i + 21) === "automatically_derived" && (i === 0 || !isAsciiWordChar(text.slice(i - 1, i)));
}
/**
 * What follows the word `automatically_derived`, read from `i` of `text` in `state` with the context's digits so far in
 * `digits`, as rustc's record writes it: spaces, `/*`, spaces, digits, `#`, the context's digits, spaces, `*\/`, spaces
 * and `]`. The context's digits, or "" when the text from `i` isn't that shape. The states: 0 spaces before the `/`, 1
 * the `*`, 2 spaces before the digits, 3 the digits before the `#`, 4 the context's first digit, 5 its digits, 6 spaces
 * before the `*`, 7 the `/`, 8 spaces before the `]`.
 */
//@ pure
function contextFrom(text, i, state, digits) {
    //@ type i nat
    //@ decreases text.length - i
    if (i >= text.length)
        return "";
    const c = text.slice(i, i + 1);
    const digit = digitOf(c);
    const space = isSpace(c);
    if (state === 0 && space)
        return contextFrom(text, i + 1, 0, digits);
    if (state === 0 && c === "/")
        return contextFrom(text, i + 1, 1, digits);
    if (state === 1 && c === "*")
        return contextFrom(text, i + 1, 2, digits);
    if (state === 2 && space)
        return contextFrom(text, i + 1, 2, digits);
    if (state === 2 && digit >= 0)
        return contextFrom(text, i + 1, 3, digits);
    if (state === 3 && digit >= 0)
        return contextFrom(text, i + 1, 3, digits);
    if (state === 3 && c === "#")
        return contextFrom(text, i + 1, 4, digits);
    if (state === 4 && digit >= 0)
        return contextFrom(text, i + 1, 5, c);
    if (state === 5 && digit >= 0)
        return contextFrom(text, i + 1, 5, digits + c);
    if (state === 5 && space)
        return contextFrom(text, i + 1, 6, digits);
    if (state === 5 && c === "*")
        return contextFrom(text, i + 1, 7, digits);
    if (state === 6 && space)
        return contextFrom(text, i + 1, 6, digits);
    if (state === 6 && c === "*")
        return contextFrom(text, i + 1, 7, digits);
    if (state === 7 && c === "/")
        return contextFrom(text, i + 1, 8, digits);
    if (state === 8 && space)
        return contextFrom(text, i + 1, 8, digits);
    if (state === 8 && c === "]")
        return digits;
    return "";
}
/** The digits of the syntax context the word `automatically_derived` at `i` of `text` names, as contextFrom reads what follows it, or "". */
//@ pure
function derivedContextAt(text, i) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === derivedContextAt(text, i)
    //@ type i nat
    if (!derivedWordAt(text, i))
        return "";
    return contextFrom(text, i + 21, 0, "");
}
/** The context at `i`, as derivedContextAt says, read with a loop so that a long text can't exhaust the stack. */
function readDerivedContextAt(text, i) {
    //@ type i nat
    //@ type pos nat
    // Note: the rule itself, read with a loop so that a long text can't exhaust the stack.
    //@ ensures \result === derivedContextAt(text, i)
    if (!derivedWordAt(text, i))
        return "";
    let state = 0;
    let digits = "";
    let done = false;
    let result = "";
    let pos = i + 21;
    while (pos < text.length && !done) {
        //@ invariant contextFrom(text, i + 21, 0, "") === (done ? result : contextFrom(text, pos, state, digits))
        //@ decreases text.length - pos
        const c = text.slice(pos, pos + 1);
        const digit = digitOf(c);
        const space = isSpace(c);
        if (state === 0 && space)
            state = 0;
        else if (state === 0 && c === "/")
            state = 1;
        else if (state === 1 && c === "*")
            state = 2;
        else if (state === 2 && space)
            state = 2;
        else if (state === 2 && digit >= 0)
            state = 3;
        else if (state === 3 && digit >= 0)
            state = 3;
        else if (state === 3 && c === "#")
            state = 4;
        else if (state === 4 && digit >= 0) {
            state = 5;
            digits = c;
        }
        else if (state === 5 && digit >= 0)
            digits = digits + c;
        else if (state === 5 && space)
            state = 6;
        else if (state === 5 && c === "*")
            state = 7;
        else if (state === 6 && space)
            state = 6;
        else if (state === 6 && c === "*")
            state = 7;
        else if (state === 7 && c === "/")
            state = 8;
        else if (state === 8 && space)
            state = 8;
        else if (state === 8 && c === "]") {
            result = digits;
            done = true;
        }
        else {
            result = "";
            done = true;
        }
        pos = pos + 1;
    }
    if (!done)
        return "";
    return result;
}
/** The digits of the syntax context an impl's attributes name after their first `automatically_derived` in that shape, or "". */
function derivedContext(attributes) {
    //@ type pos nat
    // An impl's derive is read from the context's digits after the first automatically_derived its attributes write as automatically_derived /* n#c */ ], c
    //@ ensures \result !== "" ==> exists(i: nat, i < attributes.length && derivedContextAt(attributes, i) === \result && forall(j: nat, j < i ==> derivedContextAt(attributes, j) === ""))
    //@ ensures \result === "" ==> forall(j: nat, j < attributes.length ==> derivedContextAt(attributes, j) === "")
    let found = "";
    let pos = 0;
    while (pos < attributes.length && found === "") {
        //@ invariant pos <= attributes.length
        //@ invariant found !== "" ==> exists(i: nat, i < pos && derivedContextAt(attributes, i) === found && forall(j: nat, j < i ==> derivedContextAt(attributes, j) === ""))
        //@ invariant found === "" ==> forall(j: nat, j < pos ==> derivedContextAt(attributes, j) === "")
        //@ decreases attributes.length - pos
        found = readDerivedContextAt(attributes, pos);
        pos = pos + 1;
    }
    return found;
}
/** Whether `text` is one or more decimal digits. */
//@ pure
function allDigits(text) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === allDigits(text)
    return text.length > 0 && digitsEnd(text, 0) === text.length;
}
/** Whether `c` ends a line for a regular expression's `.`: a line feed, a carriage return, or U+2028 or U+2029. */
//@ pure
function isLineEnd(c) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isLineEnd(c)
    return c === "\n" || c === "\r" || c === "\u2028" || c === "\u2029";
}
/** Where the run of digits that ends at `to` of `text` starts: the run is all digits, and the character before it, if any, isn't one. */
function digitRunStart(text, to) {
    //@ type d nat
    //@ requires 0 <= to && to <= text.length
    // Note: one step of reading a span back from its end.
    //@ ensures 0 <= \result && \result <= to
    //@ ensures forall(k: nat, \result <= k && k < to ==> digitOf(text.slice(k, k + 1)) >= 0)
    //@ ensures \result === 0 || digitOf(text.slice(\result - 1, \result)) < 0
    let d = 0;
    let more = d < to && digitOf(text.slice(to - d - 1, to - d)) >= 0;
    while (more) {
        //@ invariant d <= to
        //@ invariant forall(k: nat, to - d <= k && k < to ==> digitOf(text.slice(k, k + 1)) >= 0)
        //@ invariant more === (d < to && digitOf(text.slice(to - d - 1, to - d)) >= 0)
        //@ decreases text.length - d
        d = d + 1;
        more = d < to && digitOf(text.slice(to - d - 1, to - d)) >= 0;
    }
    return to - d;
}
/** Whether the first `to` characters of `text` hold no line end. */
function oneLineUpTo(text, to) {
    //@ type j nat
    //@ requires 0 <= to && to <= text.length
    // Note: one step of reading a span's file.
    //@ ensures \result === forall(k: nat, k < to ==> !isLineEnd(text.slice(k, k + 1)))
    let oneLine = true;
    let j = 0;
    while (j < to) {
        //@ invariant j <= to
        //@ invariant oneLine === forall(k: nat, k < j ==> !isLineEnd(text.slice(k, k + 1)))
        //@ decreases text.length - j
        if (isLineEnd(text.slice(j, j + 1)))
            oneLine = false;
        j = j + 1;
    }
    return oneLine;
}
/**
 * `text`, trimmed, read as rustc prints a span, `file:line:column: line:column (#context)`, from its end back: the
 * file is everything before the colon its four numbers follow.
 */
function readSpanText(text) {
    //@ type n nat
    // A span reads exactly when the text is file:line:column: line:column (#context) with each number and the context digits and the file one line, and then reads as those
    //@ ensures \result.ok ==> text === \result.file + ":" + \result.fromLine + ":" + \result.fromColumn + ": " + \result.toLine + ":" + \result.toColumn + " (#" + \result.context + ")"
    //@ ensures \result.ok ==> allDigits(\result.fromLine) && allDigits(\result.fromColumn) && allDigits(\result.toLine) && allDigits(\result.toColumn) && allDigits(\result.context)
    //@ ensures \result.ok ==> \result.file.length > 0 && forall(k: nat, k < \result.file.length ==> !isLineEnd(\result.file.slice(k, k + 1)))
    //@ ensures forall(file: string, forall(a: string, forall(b: string, forall(c: string, forall(d: string, forall(x: string, text === file + ":" + a + ":" + b + ": " + c + ":" + d + " (#" + x + ")" && file.length > 0 && forall(k: nat, k < file.length ==> !isLineEnd(file.slice(k, k + 1))) && allDigits(a) && allDigits(b) && allDigits(c) && allDigits(d) && allDigits(x) ==> \result.ok && \result.file === file && \result.fromLine === a && \result.fromColumn === b && \result.toLine === c && \result.toColumn === d && \result.context === x))))))
    const none = { ok: false, file: "", fromLine: "", fromColumn: "", toLine: "", toColumn: "", context: "" };
    const n = text.length;
    if (n < 1 || text.slice(n - 1, n) !== ")")
        return none;
    const c0 = digitRunStart(text, n - 1);
    if (c0 === n - 1 || c0 < 3 || text.slice(c0 - 3, c0) !== " (#")
        return none;
    const t0 = digitRunStart(text, c0 - 3);
    if (t0 === c0 - 3 || t0 < 1 || text.slice(t0 - 1, t0) !== ":")
        return none;
    const l0 = digitRunStart(text, t0 - 1);
    if (l0 === t0 - 1 || l0 < 2 || text.slice(l0 - 2, l0) !== ": ")
        return none;
    const f0 = digitRunStart(text, l0 - 2);
    if (f0 === l0 - 2 || f0 < 1 || text.slice(f0 - 1, f0) !== ":")
        return none;
    const e0 = digitRunStart(text, f0 - 1);
    if (e0 === f0 - 1 || e0 < 2 || text.slice(e0 - 1, e0) !== ":")
        return none;
    if (!oneLineUpTo(text, e0 - 1))
        return none;
    return { ok: true, file: text.slice(0, e0 - 1), fromLine: text.slice(e0, f0 - 1), fromColumn: text.slice(f0, l0 - 2), toLine: text.slice(l0, t0 - 1), toColumn: text.slice(t0, c0 - 3), context: text.slice(c0, n - 1) };
}
/** The digits of a local expansion's number as rustc prints its id, `crate0::{{expn12}}` with no spaces around it, or "" for another crate's. */
function localExpansionOf(text) {
    //@ type n nat
    // A local expansion's number is read only from crate0::{{expn digits }}, as those digits, and any other id reads as none
    //@ ensures \result === (text.length > 16 && text.slice(0, 14) === "crate0::{{expn" && text.slice(text.length - 2, text.length) === "}}" && allDigits(text.slice(14, text.length - 2)) ? text.slice(14, text.length - 2) : "")
    const n = text.length;
    if (n <= 16 || text.slice(0, 14) !== "crate0::{{expn" || text.slice(n - 2, n) !== "}}")
        return "";
    const digits = text.slice(14, n - 2);
    if (skipDigits(digits, 0) !== digits.length)
        return "";
    return digits;
}
/** Whether the token at `i` of `tokens` is kept when an expansion is compared: all but a comma right before a closing brace. */
//@ pure
function keptToken(tokens, i) {
    //@ type i nat
    // An expansion is compared token by token, leaving out only a comma right before a closing brace
    //@ ensures \result === !(tokens[i] === "," && i + 1 < tokens.length && tokens[i + 1] === "}")
    return !(tokens[i] === "," && i + 1 < tokens.length && tokens[i + 1] === "}");
}
/** How many of the first `n` of `starts` are at or before `offset`. */
//@ pure
function countAtOrBefore(starts, offset, n) {
    //@ type n nat
    //@ decreases n
    if (n === 0)
        return 0;
    if (n <= starts.length && starts[n - 1] <= offset)
        return countAtOrBefore(starts, offset, n - 1) + 1;
    return countAtOrBefore(starts, offset, n - 1);
}
/** How many of `starts`, which never decrease, are at or before `offset`, found by a binary search. */
function countStartsUpTo(starts, offset) {
    //@ type low nat
    //@ type high nat
    //@ type middle nat
    //@ requires forall(k: nat, k + 1 < starts.length ==> starts[k] <= starts[k + 1])
    // Note: the count the lookups below read, found in log time.
    //@ ensures \result >= 0 && \result <= starts.length
    //@ ensures forall(j: nat, j < \result ==> starts[j] <= offset)
    //@ ensures forall(j: nat, \result <= j && j < starts.length ==> starts[j] > offset)
    let low = 0;
    let high = starts.length;
    while (low < high) {
        //@ invariant low <= high && high <= starts.length
        //@ invariant forall(j: nat, j < low ==> starts[j] <= offset)
        //@ invariant forall(j: nat, high <= j && j < starts.length ==> starts[j] > offset)
        //@ decreases high - low
        const middle = Math.floor((low + high) / 2);
        if (middle < starts.length && starts[middle] <= offset)
            low = middle + 1;
        else
            high = middle;
    }
    return low;
}
/**
 * For each place, in the order of their starts, the index of the place among it and those before it that differs and
 * ends last, the first of those that end last, or -1 when none of them differs.
 */
function furthestDiffering(ends, differs) {
    //@ type k nat
    //@ requires ends.length === differs.length
    // Note: what the lookup of a place around a stretch reads, built once.
    //@ ensures \result.length === ends.length
    //@ ensures forall(k: nat, k < ends.length ==> \result[k] >= 0 - 1 && \result[k] <= k)
    //@ ensures forall(k: nat, k < ends.length && \result[k] >= 0 ==> differs[\result[k]])
    //@ ensures forall(k: nat, forall(j: nat, j <= k && k < ends.length && differs[j] ==> \result[k] >= 0 && ends[j] <= ends[\result[k]]))
    //@ ensures forall(k: nat, forall(j: nat, k < ends.length && j < \result[k] && differs[j] ==> ends[j] < ends[\result[k]]))
    const result = [];
    let best = 0 - 1;
    let k = 0;
    while (k < ends.length) {
        //@ invariant k <= ends.length && result.length === k
        //@ invariant best >= 0 - 1 && best < k
        //@ invariant best >= 0 ==> differs[best]
        //@ invariant forall(j: nat, j < k && differs[j] ==> best >= 0 && ends[j] <= ends[best])
        //@ invariant forall(j: nat, j < best && differs[j] ==> ends[j] < ends[best])
        //@ invariant forall(i: nat, i < k ==> result[i] >= 0 - 1 && result[i] <= i)
        //@ invariant forall(i: nat, i < k && result[i] >= 0 ==> differs[result[i]])
        //@ invariant forall(i: nat, forall(j: nat, j <= i && i < k && differs[j] ==> result[i] >= 0 && ends[j] <= ends[result[i]]))
        //@ invariant forall(i: nat, forall(j: nat, i < k && j < result[i] && differs[j] ==> ends[j] < ends[result[i]]))
        //@ decreases ends.length - k
        if (differs[k] && (best < 0 || ends[k] > ends[best]))
            best = k;
        result.push(best);
        k = k + 1;
    }
    return result;
}
/**
 * Among places whose `starts` never decrease, with `furthest` from furthestDiffering, the index of one that differs and
 * lies around the stretch from `start` to `end`, starting at or before `start` and ending at or after `end`, or -1.
 */
function aroundOf(starts, ends, differs, furthest, start, end) {
    //@ requires ends.length === starts.length && differs.length === starts.length && furthest.length === starts.length
    //@ requires forall(k: nat, k + 1 < starts.length ==> starts[k] <= starts[k + 1])
    //@ requires forall(k: nat, k < starts.length ==> furthest[k] >= 0 - 1 && furthest[k] <= k)
    //@ requires forall(k: nat, k < starts.length && furthest[k] >= 0 ==> differs[furthest[k]])
    //@ requires forall(k: nat, forall(j: nat, j <= k && k < starts.length && differs[j] ==> furthest[k] >= 0 && ends[j] <= ends[furthest[k]]))
    // A place lies around a stretch exactly when one that differs starts at or before the stretch's start and ends at or after its end
    //@ ensures \result >= 0 - 1
    //@ ensures \result >= 0 ==> \result < starts.length && differs[\result] && starts[\result] <= start && ends[\result] >= end
    //@ ensures \result < 0 ==> forall(j: nat, j < starts.length && differs[j] && starts[j] <= start ==> ends[j] < end)
    const count = countStartsUpTo(starts, start);
    if (count <= 0 || count > furthest.length)
        return 0 - 1;
    const best = furthest[count - 1];
    // The key is best - 0, a number by how it is built, for the backend's check of element reads: best comes from a lookup.
    if (best < 0 || best >= ends.length || ends[best - 0] < end)
        return 0 - 1;
    return best;
}
/** The sum of the first `k` of `lengths`. */
//@ pure
function lengthsBefore(lengths, k) {
    //@ type k nat
    //@ decreases k
    if (k === 0)
        return 0;
    return lengthsBefore(lengths, k - 1) + (k <= lengths.length ? lengths[k - 1] : 0);
}
/** Where each mark starts in the text with the marks put in: its offset in the text without them, plus the lengths of the marks before it. */
function markedStarts(ats, lengths) {
    //@ type k nat
    //@ requires ats.length === lengths.length
    // Note: what the lookup of an offset in a marked text reads, built once.
    //@ ensures \result.length === ats.length
    //@ ensures forall(k: nat, k < ats.length ==> \result[k] === ats[k] + lengthsBefore(lengths, k))
    const result = [];
    let shift = 0;
    let k = 0;
    while (k < ats.length) {
        //@ invariant k <= ats.length && result.length === k
        //@ invariant shift === lengthsBefore(lengths, k)
        //@ invariant forall(i: nat, i < k ==> result[i] === ats[i] + lengthsBefore(lengths, i))
        //@ decreases ats.length - k
        result.push(ats[k] + shift);
        shift = shift + lengths[k];
        k = k + 1;
    }
    return result;
}
/**
 * For marks put in a text, `ats` and `lengths` in the order of `ats`, with `starts` from markedStarts, the offset in the
 * text without the marks of `offset` in the text with them, or none when it falls inside a mark.
 */
function unmarkedAt(ats, lengths, starts, offset) {
    //@ requires lengths.length === ats.length && starts.length === ats.length
    //@ requires forall(k: nat, k < ats.length ==> starts[k] === ats[k] + lengthsBefore(lengths, k))
    //@ requires forall(k: nat, k + 1 < starts.length ==> starts[k] <= starts[k + 1])
    // An offset in a marked text reads back as itself less the lengths of the marks that start at or before it, or as none when it is inside the last of them
    //@ ensures \result.inside === (countAtOrBefore(starts, offset, starts.length) > 0 && offset < starts[countAtOrBefore(starts, offset, starts.length) - 1] + lengths[countAtOrBefore(starts, offset, starts.length) - 1])
    //@ ensures !\result.inside ==> forall(c: nat, c === countAtOrBefore(starts, offset, starts.length) ==> \result.offset === offset - lengthsBefore(lengths, c))
    //@ ensures countAtOrBefore(starts, offset, starts.length) <= starts.length
    const count = countStartsUpTo(starts, offset);
    if (count <= 0 || count > starts.length)
        return { inside: false, offset: offset };
    const last = count - 1;
    if (offset < starts[last] + lengths[last])
        return { inside: true, offset: 0 };
    return { inside: false, offset: offset - (starts[last] - ats[last]) - lengths[last] };
}
// The spot functions: exact answers, each proved from the contracts above alone, and each run by derive-rules.test.ts.
// They sit here, beside the helpers their contracts name: lsc writes an imported function's contract into another module
// with those helpers unqualified and without their module, so a spot in derive-rules.test.ts can't build.
// pdd_spot: a text that isn't one character is no digit.
//@ ensures \result === 0 - 1
function spotEmptyIsNoDigit() {
    return digitOf("");
}
// pdd_spot: a derive's list opens at the ( after the word and its spaces.
//@ ensures \result === 9
function spotListOpensAfterSpaces() {
    return deriveListOpen("#[derive (Clone)]", 2);
}
// pdd_spot: a word that only ends in derive opens no list.
//@ ensures \result === 0 - 1
function spotLongerWordOpensNone() {
    return deriveListOpen("#[my_derive(Clone)]", 5);
}
// pdd_spot: a word character right before derive at 1 keeps it from being the word.
//@ ensures \result === 0 - 1
function spotWordCharBeforeOpensNone() {
    return deriveListOpen("_derive(A)", 1);
}
// pdd_spot: the word derive with no ( after it opens no list.
//@ ensures \result === 0 - 1
function spotDeriveWithoutListOpensNone() {
    return deriveListOpen("derive = 1", 0);
}
// pdd_spot: an entry's path leaves its spaces out, and its name is the piece after the last ::.
//@ ensures \result.path === "core::cmp::Eq" && \result.name === "Eq" && \result.start === 1 && \result.end === 18
function spotEntryPathAndName() {
    return entryAt(" core :: cmp :: Eq ", 0, 19);
}
// pdd_spot: a path split at :: from the left, as split does, keeps the third colon in its last piece.
//@ ensures \result.name === ":b"
function spotTripleColonName() {
    return entryAt("a:::b", 0, 5);
}
// pdd_spot: automatically_derived's comment names the syntax context after its #.
//@ ensures \result === "4"
function spotDerivedContext() {
    return derivedContext("#[automatically_derived /* 442#4 */]");
}
// pdd_spot: a longer word that ends in automatically_derived names no context.
//@ ensures \result === ""
function spotPrefixedWordNamesNone() {
    return derivedContext("#[not_automatically_derived /* 1#2 */]");
}
// pdd_spot: automatically_derived with no comment names no context.
//@ ensures \result === ""
function spotNoCommentNamesNone() {
    return derivedContext("#[automatically_derived]");
}
// pdd_spot: a span reads its file, numbers and context from the end back.
//@ ensures \result.ok && \result.file === "src/lib.rs" && \result.fromLine === "22" && \result.toColumn === "47" && \result.context === "9"
function spotSpanRead() {
    return readSpanText("src/lib.rs:22:42: 22:47 (#9)");
}
// pdd_spot: a file whose name holds colons keeps them.
//@ ensures \result.ok && \result.file === "C:/w/a:b.rs"
function spotSpanFileWithColons() {
    return readSpanText("C:/w/a:b.rs:3:14: 3:19 (#0)");
}
// pdd_spot: a text with no numbers reads as no span.
//@ ensures !\result.ok
function spotNoSpan() {
    return readSpanText("no-location (#0)");
}
// pdd_spot: a local expansion's id reads as its number's digits.
//@ ensures \result === "12"
function spotLocalExpansion() {
    return localExpansionOf("crate0::{{expn12}}");
}
// pdd_spot: another crate's expansion reads as none.
//@ ensures \result === ""
function spotOtherCrateExpansion() {
    return localExpansionOf("crate1::{{expn12}}");
}
// pdd_spot: a comma right before a closing brace is left out.
//@ ensures \result === false
function spotCommaBeforeBraceDropped() {
    return keptToken(["x", ",", "}"], 1);
}
// pdd_spot: a comma before anything else is kept.
//@ ensures \result === true
function spotCommaBeforeParenKept() {
    return keptToken([",", ")"], 0);
}
// pdd_spot: a place that differs and lies around the stretch is found.
//@ ensures \result === 1
function spotPlaceAround() {
    const ends = [10, 4, 6];
    const differs = [false, true, true];
    return aroundOf([0, 2, 5], ends, differs, furthestDiffering(ends, differs), 3, 4);
}
// pdd_spot: of places that differ and end alike, the first is the one that ends last.
//@ ensures \result === 0
function spotEarliestOfEqualEnds() {
    const furthest = furthestDiffering([5, 5], [true, true]);
    return furthest.length > 1 ? furthest[1] : 1;
}
// pdd_spot: a place around the stretch that doesn't differ is never found.
//@ ensures \result === 0 - 1
function spotSamePlaceNotFound() {
    const ends = [10, 4, 6];
    const differs = [false, true, true];
    return aroundOf([0, 2, 5], ends, differs, furthestDiffering(ends, differs), 3, 5);
}
// pdd_spot: an offset after marks reads back less their lengths.
//@ ensures !\result.inside && \result.offset === 3
function spotOffsetAfterMarks() {
    const ats = [0, 3, 3, 10];
    const lengths = [2, 3, 1, 2];
    return unmarkedAt(ats, lengths, markedStarts(ats, lengths), 9);
}
// pdd_spot: an offset inside a mark reads back as none.
//@ ensures \result.inside
function spotOffsetInsideMark() {
    const ats = [0, 3, 3, 10];
    const lengths = [2, 3, 1, 2];
    return unmarkedAt(ats, lengths, markedStarts(ats, lengths), 6);
}
return { isSpace, isAsciiWordChar, digitOf, spacesEnd, digitsEnd, skipSpaces, skipDigits, deriveWordAt, deriveListOpen, withoutSpaces, firstNonSpace, spacesStart, lastPieceFrom, entryAt, derivedWordAt, contextFrom, derivedContextAt, readDerivedContextAt, derivedContext, allDigits, isLineEnd, digitRunStart, oneLineUpTo, readSpanText, localExpansionOf, keptToken, countAtOrBefore, countStartsUpTo, furthestDiffering, aroundOf, lengthsBefore, markedStarts, unmarkedAt, spotEmptyIsNoDigit, spotListOpensAfterSpaces, spotLongerWordOpensNone, spotWordCharBeforeOpensNone, spotDeriveWithoutListOpensNone, spotEntryPathAndName, spotTripleColonName, spotDerivedContext, spotPrefixedWordNamesNone, spotNoCommentNamesNone, spotSpanRead, spotSpanFileWithColons, spotNoSpan, spotLocalExpansion, spotOtherCrateExpansion, spotCommaBeforeBraceDropped, spotCommaBeforeParenKept, spotPlaceAround, spotEarliestOfEqualEnds, spotSamePlaceNotFound, spotOffsetAfterMarks, spotOffsetInsideMark };
})();

// derives.ts
const module_backends_verus_derives = (() => {
const { aroundOf, deriveListOpen, derivedContext, entryAt, furthestDiffering, keptToken, localExpansionOf, markedStarts, readSpanText, unmarkedAt } = module_backends_verus_derive_rules;
const { closingBracket } = module_backends_verus_rust_text_rules;
const { maskRust } = module_backends_verus_rusttext;
/**
 * Which macro rustc ran for each derive, read from rustc's own record of its macro expansions: the hygiene data that
 * `-Zunpretty=expanded,hygiene -Zverbose-internals` prints after the expanded crate. For each expansion it records the
 * kind of macro and the name the code wrote, where the code invoked it, the expansion it ran in, and the macro's
 * definition (`macro_def_id`, `def_site`); for each syntax context, the expansion that made it. The trust account
 * credits a derive's impl to the compiler only when this record shows rustc's built-in derive wrote it (see account.ts).
 * The record is rustc's debug output, read line by line by its indentation: anything else in it reads as no record, and
 * no derive is credited.
 */
/** `probe/src/lib.rs:6:14: 6:19 (#0)`, as rustc prints a span. */
function readSpan(text) {
    const span = readSpanText(text.trim());
    if (!span.ok)
        return undefined;
    return { file: span.file, from: [Number(span.fromLine), Number(span.fromColumn)], to: [Number(span.toLine), Number(span.toColumn)], root: span.context === "0" };
}
/** The number of a local expansion as rustc prints its id (`crate0::{{expn12}}`), or none for another crate's. */
const localExpansion = (text) => {
    const found = localExpansionOf(text.trim());
    return found === "" ? undefined : Number(found);
};
/** The leading spaces of a line. */
const indentOf = (line) => line.length - line.trimStart().length;
/**
 * The fields of the debug-printed struct whose fields start at line `at`, each indented by `indent`: each field's name
 * and its value, a value spread over several lines joined with its spaces left out. It stops at the first line indented
 * less, the struct's closing brace.
 */
function fieldsAt(lines, at, indent) {
    const fields = new Map();
    let index = at;
    while (index < lines.length && indentOf(lines[index]) >= indent) {
        const line = lines[index];
        const found = indentOf(line) === indent ? /^\s*([a-z_]+): (.*)$/.exec(line) : null;
        if (!found) {
            index++;
            continue;
        }
        let value = found[2];
        index++;
        if (/[([{]$/.test(value)) {
            const parts = [value];
            while (index < lines.length && indentOf(lines[index]) > indent)
                parts.push(lines[index++].trim());
            if (index < lines.length)
                parts.push(lines[index++].trim());
            value = parts.join("");
        }
        fields.set(found[1], value.replace(/,$/, ""));
    }
    return { fields, next: index };
}
/** The lines of the list named `name` directly in the record, between its `[` and its `]`, each list entry indented by 8. */
function listLines(lines, name) {
    const start = lines.indexOf(`    ${name}: [`);
    if (start < 0)
        return undefined;
    const end = lines.indexOf("    ],", start + 1);
    return end < 0 ? undefined : lines.slice(start + 1, end);
}
/** An expansion from the fields rustc prints for it. */
function expansionOf(fields) {
    const kind = /^Macro\((\w+),"((?:[^"\\]|\\.)*)",?\)$/.exec((fields.get("kind") ?? "").replace(/\s+/g, ""));
    const parent = localExpansion(fields.get("parent") ?? "");
    const call = readSpan(fields.get("call_site") ?? "");
    const definition = /^Some\(DefId\(\d+:(\d+) ~ (.+)\),?\)$/.exec(fields.get("macro_def_id") ?? "");
    const site = fields.get("def_site") ?? "";
    return {
        kind: kind?.[1] ?? "",
        name: kind?.[2]?.replace(/\\(.)/g, "$1") ?? "",
        ...parent === undefined ? {} : { parent },
        ...call === undefined ? {} : { call },
        ...definition === null || !readSpan(site) ? {} : { macro: { path: definition[2].replace(/\[[0-9a-f]+\]/g, ""), identity: `${definition[1]} ~ ${definition[2]} @ ${site.replace(/ \(#\d+\)$/, "")}` } },
    };
}
/**
 * rustc's record of its macro expansions, read from what `-Zunpretty=expanded,hygiene -Zverbose-internals` prints: the
 * last `HygieneData` comment in `output`, its local expansions in order (an entry rustc left empty reads as none), and
 * its syntax contexts in order. Undefined when there is no such record, or it doesn't read as one.
 */
function readHygiene(output) {
    const start = output.lastIndexOf("\n/*\nHygieneData {\n");
    if (start < 0)
        return undefined;
    const lines = output.slice(start + 4).split("\n");
    const local = listLines(lines, "local_expn_data");
    const contexts = listLines(lines, "syntax_context_data");
    if (local === undefined || contexts === undefined)
        return undefined;
    const expansions = [];
    for (let at = 0; at < local.length;) {
        const line = local[at];
        if (line === "        None,") {
            expansions.push(undefined);
            at++;
        }
        else if (line === "        Some(" && local[at + 1] === "            ExpnData {") {
            const { fields, next } = fieldsAt(local, at + 2, 16);
            if (local[next] !== "            }," || local[next + 1] !== "        ),")
                return undefined;
            expansions.push(expansionOf(fields));
            at = next + 2;
        }
        else
            return undefined;
    }
    const made = [];
    for (let at = 0; at < contexts.length;) {
        if (contexts[at] !== "        SyntaxContextData {")
            return undefined;
        const { fields, next } = fieldsAt(contexts, at + 1, 12);
        if (contexts[next] !== "        },")
            return undefined;
        made.push(localExpansion(fields.get("outer_expn") ?? ""));
        at = next + 1;
    }
    return { expansions, contexts: made };
}
/**
 * The expansion that made the syntax context written in the hygiene comment right after `automatically_derived` in an
 * impl's attributes (`#[automatically_derived /* 442#4 *\/]`): the derive that wrote the impl.
 */
function derivingExpansion(attributes, record) {
    const context = derivedContext(attributes);
    const made = context === "" ? undefined : record.contexts[Number(context)];
    return made === undefined ? undefined : record.expansions[made];
}
/**
 * The derives written in each `derive(…)` among the attributes of masked Rust `code` from `from` to `to` (a `cfg_attr`'s
 * among them), in order. A word that only ends in `derive` (`my_derive`) isn't one.
 */
function deriveEntries(code, from, to) {
    const entries = [];
    const attributes = code.slice(from, to);
    for (let found = attributes.indexOf("derive"); found >= 0; found = attributes.indexOf("derive", found + 6)) {
        const open = deriveListOpen(attributes, found);
        if (open < 0)
            continue;
        const close = closingBracket(attributes, open);
        let at = open + 1;
        for (const entry of attributes.slice(open + 1, close - 1).split(",")) {
            const read = entryAt(attributes, at, at + entry.length);
            if (read.path)
                entries.push({ path: read.path, name: read.name, start: from + read.start, end: from + read.end });
            at += entry.length + 1;
        }
    }
    return entries;
}
/**
 * A lookup over `places`, all in one file: for a stretch from `start` to `end`, one of the places around it (starting at
 * or before `start` and ending at or after `end`) whose value `differs` says differs, if any. It sorts the places once
 * and answers each lookup with a binary search, so `n` lookups over `m` places take time that grows as (n + m) log m.
 */
function aroundLookup(places, differs) {
    const sorted = [...places].sort((a, b) => a.start - b.start);
    const starts = sorted.map(place => place.start);
    const ends = sorted.map(place => place.end);
    const flags = sorted.map(place => differs(place.value));
    const furthest = furthestDiffering(ends, flags);
    return (start, end) => {
        const found = aroundOf(starts, ends, flags, furthest, start, end);
        return found < 0 ? undefined : sorted[found];
    };
}
/**
 * Lookups over places in many files (`places`, each with its file), grouped by file in one pass: for a stretch of a file
 * from `start` to `end` and a key `except`, one of that file's places around the stretch whose value's `key` isn't
 * `except`, if any (see aroundLookup). Each file's lookup for each `except` is built once, when first asked.
 */
function aroundIndex(places, key) {
    const byFile = new Map();
    for (const place of places) {
        let list = byFile.get(place.file);
        if (list === undefined)
            byFile.set(place.file, list = []);
        list.push({ start: place.start, end: place.end, value: place.value });
    }
    const lookups = new Map();
    return (file, start, end, except) => {
        const id = `${file}\0${except}`;
        let lookup = lookups.get(id);
        if (lookup === undefined)
            lookups.set(id, lookup = aroundLookup(byFile.get(file) ?? [], value => key(value) !== except));
        return lookup(start, end);
    };
}
/** Rust's punctuation of more than one character, the longest first, which a token is read as when its characters are written together. */
const joined = ["<<=", ">>=", "...", "..=", "::", "->", "=>", "==", "!=", "<=", ">=", "&&", "||", "+=", "-=", "*=", "/=", "%=", "^=", "&=", "|=", "<<", ">>", ".."];
/**
 * The tokens of Rust `text`, as far as comparing two expansions needs: each literal (a string, raw string, byte string
 * or char) as written, every character of it kept; each identifier, keyword, lifetime and number; and each piece of
 * punctuation, characters written together read as Rust's longest punctuation they make (`&&` is one token, `& &` two).
 * Comments, rustc's record's among them, and whitespace separate tokens and are left out.
 */
function rustTokens(text) {
    const { code, literals } = maskRust(text);
    const found = [];
    let literal = 0;
    for (let at = 0; at < code.length;) {
        while (literal < literals.length && literals[literal].end <= at)
            literal++;
        const next = literals[literal];
        if (next !== undefined && next.start === at) {
            found.push(text.slice(next.start, next.end));
            at = next.end;
            continue;
        }
        const rest = code.slice(at, at + 64);
        const word = /^(?:r#)?[\p{ID_Start}_][\p{ID_Continue}]*|^'[\p{ID_Start}_][\p{ID_Continue}]*|^[0-9][0-9A-Za-z_]*(?:\.[0-9][0-9A-Za-z_]*)?/u.exec(rest);
        if (/^\s/.test(rest))
            at++;
        else if (word !== null) {
            // A word longer than the look-ahead is read to its end.
            let end = at + word[0].length;
            while (end < code.length && /[\p{ID_Continue}]/u.test(code[end]))
                end++;
            found.push(code.slice(at, end));
            at = end;
        }
        else {
            const punctuation = joined.find(piece => code.startsWith(piece, at)) ?? code[at];
            found.push(punctuation);
            at += punctuation.length;
        }
    }
    return found;
}
/**
 * Rust `text`, perhaps printed by rustc with its record (`-Zunpretty=expanded,hygiene`), as one string of its tokens
 * (see rustTokens), so that the same expansion printed with and without the record reads alike. A comma right before a
 * closing brace, which rustc's printer writes or leaves out by how it breaks lines, is left out, as it changes nothing
 * the brace closes; one inside a literal is part of the literal.
 */
function recordFreeTokens(text) {
    const found = rustTokens(text);
    return found.filter((_, index) => keptToken(found, index)).join("\u0000");
}
/**
 * For a text with `marks` put in it (each at the offset `at` of the text before any mark was put in, `length`
 * characters long, in the order of `at`; marks at one offset in the order they sit), the offset in the text without the
 * marks of an offset in the text with them, or none for an offset inside a mark. Each answer is one binary search.
 */
function unmarkedOffset(marks) {
    const ats = marks.map(mark => mark.at);
    const lengths = marks.map(mark => mark.length);
    const starts = markedStarts(ats, lengths);
    return offset => {
        const back = unmarkedAt(ats, lengths, starts, offset);
        return back.inside ? undefined : back.offset;
    };
}
return { readSpan, readHygiene, derivingExpansion, deriveEntries, aroundLookup, aroundIndex, rustTokens, recordFreeTokens, unmarkedOffset };
})();

// ascii-rules.ts
const module_backends_verus_ascii_rules = (() => {
/**
 * The rules for ASCII stand-ins, as functions of plain values: which identifiers of a Rust source's code the identifier
 * regex `[\p{ID_Start}_][\p{ID_Continue}]*` reads, the source with an identifier replaced by its stand-in, and a text
 * with each whole stand-in read back as its identifier. The caller passes each text as its code points (what
 * `Array.from` gives), whether each is in a comment or literal (`masked`), and the code points of the texts that
 * start or continue an identifier (`startChars` and `partChars`), which it reads from the Unicode tables.
 *
 * The functions marked "a rule" restate a loop as a recursive definition. The contracts use them; the caller never calls them.
 */
/** Whether the code point at `i` of `text`, outside comments and literals, can start an identifier. */
function startsAt(text, masked, startChars, i) {
    //@ type i nat
    return i < text.length && i < masked.length && !masked[i] && startChars.includes(text[i]);
}
/** Whether the code point at `i` of `text`, outside comments and literals, can continue an identifier. */
function continuesAt(text, masked, partChars, i) {
    //@ type i nat
    return i < text.length && i < masked.length && !masked[i] && partChars.includes(text[i]);
}
/** Whether the code point at `i` of `text`, wherever it is, is one that can continue an identifier. */
function identifierPointAt(text, partChars, i) {
    //@ type i nat
    return i < text.length && partChars.includes(text[i]);
}
/** The code points of `chars`, as a set. */
function pointSet(chars) {
    //@ type k nat
    //@ ensures forall(x: string, \result.has(x) === chars.includes(x))
    const out = new Set();
    let k = 0;
    while (k < chars.length) {
        //@ invariant k <= chars.length
        //@ invariant forall(x: string, out.has(x) === chars.slice(0, k).includes(x))
        //@ decreases chars.length - k
        out.add(chars[k]);
        k = k + 1;
    }
    return out;
}
/** A rule: the first code point from `j` on that continues no identifier, or the text's end. */
function partEnd(text, masked, partChars, j) {
    //@ type j nat
    //@ decreases text.length - j
    if (j >= text.length)
        return text.length;
    if (!continuesAt(text, masked, partChars, j))
        return j;
    return partEnd(text, masked, partChars, j + 1);
}
/**
 * A rule: whether the identifier regex, reading on from `i`, finds an identifier that starts at `s`; `inside` says the
 * code point before `i` belongs to an identifier the regex is reading, which a code point that continues one extends.
 */
function identifierAt(text, masked, startChars, partChars, i, inside, s) {
    //@ type i nat
    //@ type s nat
    //@ decreases text.length - i
    if (i >= text.length)
        return false;
    if (inside && continuesAt(text, masked, partChars, i))
        return identifierAt(text, masked, startChars, partChars, i + 1, true, s);
    if (startsAt(text, masked, startChars, i))
        return i === s || identifierAt(text, masked, startChars, partChars, i + 1, true, s);
    return identifierAt(text, masked, startChars, partChars, i + 1, false, s);
}
/**
 * Just past the identifier code points of `text` from `j` on, `parts` being the set of `partChars`. A `j` past the text's
 * end gives the text's end, as partEnd does.
 */
function partEndAt(text, masked, parts, partChars, j) {
    //@ type j nat
    //@ type end nat
    //@ ensures forall(x: string, parts.has(x) === partChars.includes(x)) ==> \result === partEnd(text, masked, partChars, j)
    //@ ensures j >= text.length ==> \result === text.length
    if (j >= text.length)
        return text.length;
    let end = j;
    let more = true;
    while (more && end < text.length) {
        //@ invariant j <= end && end <= text.length
        //@ invariant forall(x: string, parts.has(x) === partChars.includes(x)) ==> partEnd(text, masked, partChars, end) === partEnd(text, masked, partChars, j)
        //@ invariant forall(x: string, parts.has(x) === partChars.includes(x)) ==> (!more ==> end === partEnd(text, masked, partChars, j))
        //@ decreases text.length - end + (more ? 1 : 0)
        if (end < masked.length && !masked.slice(end, end + 1)[0] && parts.has(text.slice(end, end + 1)[0]))
            end = end + 1;
        else
            more = false;
    }
    return end;
}
/** A rule: whether `a` and `b` hold the same code points from `j` on, both being as long. */
function samePointsFrom(a, b, j) {
    //@ type j nat
    //@ decreases a.length - j
    if (a.length !== b.length)
        return false;
    if (j >= a.length)
        return true;
    return a[j] === b[j] && samePointsFrom(a, b, j + 1);
}
/** A rule: the first of `names` from `k` on that is the code points `name`, or how many names there are. */
function entryFrom(names, name, k) {
    //@ type k nat
    //@ decreases names.length - k
    if (k >= names.length)
        return names.length;
    if (samePointsFrom(names[k], name, 0))
        return k;
    return entryFrom(names, name, k + 1);
}
/** A rule: whether `word` occurs in `text` at `p`, from its code point `j` on. */
function occursFrom(text, word, p, j) {
    //@ type p nat
    //@ type j nat
    //@ decreases word.length - j
    if (j >= word.length)
        return true;
    return p + j < text.length && text[p + j] === word[j] && occursFrom(text, word, p, j + 1);
}
/** A rule: whether `word` occurs whole in `text` at `p`: there, and with no identifier code point just before or just after it. */
function wholeAt(text, partChars, word, p) {
    //@ type p nat
    return word.length > 0 && p + word.length <= text.length && occursFrom(text, word, p, 0) && (p === 0 || !partChars.includes(text[p - 1])) &&
        (p + word.length >= text.length || !partChars.includes(text.slice(p + word.length, p + word.length + 1)[0]));
}
/** A rule: `text` from `p` on with each whole `word` read as `name`, left to right, the first `skip` code points being the rest of one already read. */
function replacedFrom(text, partChars, word, name, p, skip) {
    //@ type p nat
    //@ type skip nat
    //@ decreases text.length - p
    if (p >= text.length)
        return [];
    if (skip > 0)
        return replacedFrom(text, partChars, word, name, p + 1, skip - 1);
    if (wholeAt(text, partChars, word, p))
        return [...name, ...replacedFrom(text, partChars, word, name, p + 1, word.length > 0 ? word.length - 1 : 0)];
    return [text[p], ...replacedFrom(text, partChars, word, name, p + 1, 0)];
}
/** A rule: `text` with each whole stand-in, from entry `k` on in turn, read as its name. */
function readBackFrom(text, partChars, names, standIns, k) {
    //@ type k nat
    //@ decreases standIns.length - k
    if (k >= standIns.length || k >= names.length)
        return text;
    return readBackFrom(replacedFrom(text, partChars, standIns[k], names[k], 0, 0), partChars, names, standIns, k + 1);
}
/**
 * A rule: `text` from `i` on with each identifier of its code that is one of `names` replaced by that name's stand-in, the
 * first `skip` code points being the rest of an identifier already written.
 */
function standInFrom(text, masked, startChars, partChars, names, standIns, i, skip) {
    //@ type i nat
    //@ type skip nat
    //@ type e nat
    //@ type k nat
    //@ decreases text.length - i
    if (i >= text.length)
        return [];
    if (skip > 0)
        return standInFrom(text, masked, startChars, partChars, names, standIns, i + 1, skip - 1);
    if (!startsAt(text, masked, startChars, i))
        return [text[i], ...standInFrom(text, masked, startChars, partChars, names, standIns, i + 1, 0)];
    const e = partEnd(text, masked, partChars, i + 1);
    const k = entryFrom(names, text.slice(i, e), 0);
    const piece = k < names.length && k < standIns.length ? standIns.slice(k, k + 1)[0] : text.slice(i, e);
    return [...piece, ...standInFrom(text, masked, startChars, partChars, names, standIns, i + 1, e > i ? e - i - 1 : 0)];
}
/** Whether `a` and `b` are the same code points. */
function samePoints(a, b) {
    //@ type j nat
    //@ ensures \result === samePointsFrom(a, b, 0)
    if (a.length !== b.length)
        return false;
    let same = true;
    let j = 0;
    while (j < a.length) {
        //@ invariant j <= a.length
        //@ invariant samePointsFrom(a, b, 0) === (same && samePointsFrom(a, b, j))
        //@ decreases a.length - j
        if (a[j] !== b[j])
            same = false;
        j = j + 1;
    }
    return same;
}
/**
 * The first of `names` that is the code points `name`, or how many names there are, found through `index`, which maps
 * each name's text to where it is in `names`.
 */
function entryAt(index, names, name) {
    //@ requires forall(m: nat, m < names.length ==> index.has(names[m].join("")) && index.get(names[m].join("")) === m)
    //@ ensures \result === entryFrom(names, name, 0)
    const k = index.get(name.join(""));
    // A place that isn't a whole number is no place in names, whatever else the caller's map holds. Lean reads every number
    // as whole, so there Math.trunc(k) is k and the test is JavaScript's alone.
    if (k === undefined || k < 0 || k >= names.length || Math.trunc(k) !== k)
        return names.length;
    // The key is k - 0, a number by how it is built, for the backend's check of element reads: k comes from a lookup.
    return samePoints(names[k - 0], name) ? k : names.length;
}
/** Whether `word` occurs whole in `text` at `p`. */
function wholeWordAt(text, partChars, word, p) {
    //@ type p nat
    //@ type j nat
    //@ ensures \result === wholeAt(text, partChars, word, p)
    if (word.length === 0 || p + word.length > text.length)
        return false;
    let same = true;
    let j = 0;
    while (j < word.length) {
        //@ invariant j <= word.length
        //@ invariant occursFrom(text, word, p, 0) === (same && occursFrom(text, word, p, j))
        //@ decreases word.length - j
        if (text.slice(p + j, p + j + 1)[0] !== word[j])
            same = false;
        j = j + 1;
    }
    return same && (p === 0 || !partChars.includes(text[p - 1])) && (p + word.length >= text.length || !partChars.includes(text.slice(p + word.length, p + word.length + 1)[0]));
}
/** `text` with each whole `word` read as `name`, left to right. */
function replaceWhole(text, partChars, word, name) {
    //@ type p nat
    //@ type j nat
    //@ ensures \result === replacedFrom(text, partChars, word, name, 0, 0)
    const out = [];
    let p = 0;
    while (p < text.length) {
        //@ invariant p <= text.length
        //@ invariant out.concat(replacedFrom(text, partChars, word, name, p, 0)) === replacedFrom(text, partChars, word, name, 0, 0)
        //@ decreases text.length - p
        if (wholeWordAt(text, partChars, word, p)) {
            let j = 0;
            while (j < name.length) {
                //@ invariant j <= name.length
                //@ invariant p + word.length <= text.length
                //@ invariant out.concat(name.slice(j, name.length)).concat(replacedFrom(text, partChars, word, name, p + word.length, 0)) === replacedFrom(text, partChars, word, name, 0, 0)
                //@ decreases name.length - j
                out.push(name[j]);
                j = j + 1;
            }
            p = p + word.length;
        }
        else {
            out.push(text.slice(p, p + 1)[0]);
            p = p + 1;
        }
    }
    return out;
}
/** `text` with each whole stand-in, entry by entry, read as its name. */
function readBack(text, partChars, names, standIns) {
    //@ type k nat
    //@ ensures \result === readBackFrom(text, partChars, names, standIns, 0)
    let out = text;
    let k = 0;
    while (k < standIns.length && k < names.length) {
        //@ invariant readBackFrom(out, partChars, names, standIns, k) === readBackFrom(text, partChars, names, standIns, 0)
        //@ decreases standIns.length - k
        out = replaceWhole(out, partChars, standIns[k], names[k]);
        k = k + 1;
    }
    return out;
}
/**
 * `text` with each identifier of its code that is one of `names` replaced by that name's stand-in. `index` maps each
 * name's text to where it is in `names`.
 */
function toStandInPoints(text, masked, startChars, partChars, names, index, standIns) {
    //@ type i nat
    //@ type e nat
    //@ type j nat
    //@ requires forall(m: nat, m < names.length ==> index.has(names[m].join("")) && index.get(names[m].join("")) === m)
    // The stand-in rule replaces each identifier of the code that is one of the names by that name's stand-in, and keeps every other code point as it is
    //@ ensures \result === standInFrom(text, masked, startChars, partChars, names, standIns, 0, 0)
    // Reading stand-ins back gives the original text when the stand-ins are distinct, nowhere in it and made of identifier code points, and no identifier code point touches a replaced identifier
    //@ ensures names.length === standIns.length && forall(c: nat, c < startChars.length ==> partChars.includes(startChars[c])) && forall(m: nat, m < standIns.length ==> standIns[m].length > 0 && forall(j: nat, j < standIns[m].length ==> partChars.includes(standIns[m][j]))) && forall(m: nat, forall(l: nat, m < l && l < standIns.length ==> !samePointsFrom(standIns[m], standIns[l], 0))) && forall(m: nat, forall(p: nat, m < standIns.length && p <= text.length ==> !occursFrom(text, standIns[m], p, 0))) && forall(s: nat, s < text.length && identifierAt(text, masked, startChars, partChars, 0, false, s) && entryFrom(names, text.slice(s, partEnd(text, masked, partChars, s + 1)), 0) < names.length ==> (s === 0 || !identifierPointAt(text, partChars, s - 1)) && !identifierPointAt(text, partChars, partEnd(text, masked, partChars, s + 1))) ==> readBackFrom(\result, partChars, names, standIns, 0) === text
    const starts = pointSet(startChars);
    const parts = pointSet(partChars);
    const out = [];
    let i = 0;
    while (i < text.length) {
        //@ invariant i <= text.length
        //@ invariant out.concat(standInFrom(text, masked, startChars, partChars, names, standIns, i, 0)) === standInFrom(text, masked, startChars, partChars, names, standIns, 0, 0)
        //@ invariant forall(x: string, starts.has(x) === startChars.includes(x))
        //@ invariant forall(x: string, parts.has(x) === partChars.includes(x))
        //@ decreases text.length - i
        if (i < masked.length && !masked.slice(i, i + 1)[0] && starts.has(text.slice(i, i + 1)[0])) {
            const e = partEndAt(text, masked, parts, partChars, i + 1);
            const k = entryAt(index, names, text.slice(i, e));
            // The key is k - 0, a number by how it is built, for the backend's check of element reads: k comes from a lookup.
            const piece = k >= 0 && k < names.length && k < standIns.length ? standIns[k - 0] : text.slice(i, e);
            let j = 0;
            while (j < piece.length) {
                //@ invariant j <= piece.length
                //@ invariant out.concat(piece.slice(j, piece.length)).concat(standInFrom(text, masked, startChars, partChars, names, standIns, e, 0)) === standInFrom(text, masked, startChars, partChars, names, standIns, 0, 0)
                //@ decreases piece.length - j
                out.push(piece[j]);
                j = j + 1;
            }
            i = e;
        }
        else {
            out.push(text.slice(i, i + 1)[0]);
            i = i + 1;
        }
    }
    return out;
}
// The spots sit here, beside the rules their contracts name: lsc writes an imported function's contract into the test
// module with those rules unqualified and without their module, so it can't build there.
// pdd_spot: an identifier with a stand-in is replaced by it, and the code around it stays.
//@ ensures \result === ["l", "e", "t", " ", "p", "0", ";"]
function spotStandInReplaces() {
    const index = new Map();
    index.set("é", 0);
    return toStandInPoints(["l", "e", "t", " ", "é", ";"], [false, false, false, false, false, false], ["l", "e", "t", "é", "p"], ["l", "e", "t", "é", "p", "0"], [["é"]], index, [["p", "0"]]);
}
// pdd_spot: the same word in a literal stays as written.
//@ ensures \result === ["\"", "é", "\""]
function spotLiteralKept() {
    const index = new Map();
    index.set("é", 0);
    return toStandInPoints(["\"", "é", "\""], [true, true, true], ["é", "p"], ["é", "p", "0"], [["é"]], index, [["p", "0"]]);
}
// pdd_spot: an identifier that only begins with a name is not that name.
//@ ensures \result === ["é", "x"]
function spotLongerIdentifierKept() {
    const index = new Map();
    index.set("é", 0);
    return toStandInPoints(["é", "x"], [false, false], ["é", "x", "p"], ["é", "x", "p", "0"], [["é"]], index, [["p", "0"]]);
}
// pdd_spot: a whole stand-in is read back as its name.
//@ ensures \result === ["é", " ", "x"]
function spotReadBack() {
    return readBack(["p", "0", " ", "x"], ["é", "p", "0", "x"], [["é"]], [["p", "0"]]);
}
// pdd_spot: a stand-in that runs on into more identifier code points is not read back.
//@ ensures \result === ["p", "0", "x"]
function spotPartOfLongerKept() {
    return readBack(["p", "0", "x"], ["é", "p", "0", "x"], [["é"]], [["p", "0"]]);
}
// pdd_spot: reading back what the stand-in rule wrote gives the source again.
//@ ensures \result === ["f", "n", " ", "é", "(", ")"]
function spotRoundTrip() {
    const index = new Map();
    index.set("é", 0);
    const text = ["f", "n", " ", "é", "(", ")"];
    const written = toStandInPoints(text, [false, false, false, false, false, false], ["f", "n", "é", "p"], ["f", "n", "é", "p", "0"], [["é"]], index, [["p", "0"]]);
    return readBack(written, ["f", "n", "é", "p", "0"], [["é"]], [["p", "0"]]);
}
// pdd_spot: with two names, each identifier gets its own name's stand-in.
//@ ensures \result === ["p", "0", " ", "p", "1"]
function spotTwoEntries() {
    const index = new Map();
    index.set("é", 0);
    index.set("未", 1);
    return toStandInPoints(["é", " ", "未"], [false, false, false], ["é", "未", "p"], ["é", "未", "p", "0", "1"], [["é"], ["未"]], index, [["p", "0"], ["p", "1"]]);
}
// pdd_spot: with two names, reading back gives each identifier again.
//@ ensures \result === ["é", " ", "未"]
function spotTwoEntriesRoundTrip() {
    const index = new Map();
    index.set("é", 0);
    index.set("未", 1);
    const written = toStandInPoints(["é", " ", "未"], [false, false, false], ["é", "未", "p"], ["é", "未", "p", "0", "1"], [["é"], ["未"]], index, [["p", "0"], ["p", "1"]]);
    return readBack(written, ["é", "未", "p", "0", "1"], [["é"], ["未"]], [["p", "0"], ["p", "1"]]);
}
// pdd_spot: a start past the text's end gives the text's end.
//@ ensures \result === 1
function spotPartEndAtPastEnd() {
    const parts = new Set();
    parts.add("a");
    return partEndAt(["a"], [false], parts, ["a"], 2);
}
return { startsAt, continuesAt, identifierPointAt, pointSet, partEnd, identifierAt, partEndAt, samePointsFrom, entryFrom, occursFrom, wholeAt, replacedFrom, readBackFrom, standInFrom, samePoints, entryAt, wholeWordAt, replaceWhole, readBack, toStandInPoints, spotStandInReplaces, spotLiteralKept, spotLongerIdentifierKept, spotReadBack, spotPartOfLongerKept, spotRoundTrip, spotTwoEntries, spotTwoEntriesRoundTrip, spotPartEndAtPastEnd };
})();

// ascii.ts
const module_backends_verus_ascii = (() => {
const { readBack, toStandInPoints } = module_backends_verus_ascii_rules;
const { maskRust } = module_backends_verus_rusttext;
/**
 * Verus's `--log vir` panics on an identifier that isn't ASCII, such as `fn 未验证`, and leaves a partial log. The vir tool
 * then reads a renamed copy of the crate instead: each non-ASCII identifier becomes an ASCII stand-in in the copy, and every
 * line the tool prints maps the stand-ins back, so the account names the source's own identifiers. Only the code is
 * renamed: a word in a char or string literal or a comment (`'é'`, `"café"`, `// café`) is text, not an identifier, and
 * the copy keeps it as the source writes it.
 */
const identifier = /[\p{ID_Start}_][\p{ID_Continue}]*/gu;
const nonAscii = /[^\x00-\x7F]/;
/** Each distinct identifier in the code of `texts` (see maskRust) that has a non-ASCII character, mapped to a stand-in no source uses. */
function asciiStandIns(texts) {
    const found = new Set();
    for (const text of texts)
        for (const match of maskRust(text).code.matchAll(identifier))
            if (nonAscii.test(match[0]))
                found.add(match[0]);
    const taken = (name) => texts.some(text => text.includes(name));
    const standIns = new Map();
    let next = 0;
    for (const name of [...found].sort()) {
        let standIn;
        do
            standIn = `pdd_kit_ident_${next++}`;
        while (taken(standIn));
        standIns.set(name, standIn);
    }
    return standIns;
}
const identifierStart = /^[\p{ID_Start}_]$/u;
const identifierPart = /^\p{ID_Continue}$/u;
/** The distinct code points of `points` that can start an identifier, and those that can continue one. */
function identifierTables(points) {
    const distinct = [...new Set(points)];
    return { startChars: distinct.filter(point => identifierStart.test(point)), partChars: distinct.filter(point => identifierPart.test(point)) };
}
/**
 * Rust source `text` with each identifier of its code in `standIns` replaced by its stand-in, whole identifiers only;
 * its literals and comments stay as written.
 */
function toStandIns(text, standIns) {
    const { code } = maskRust(text);
    const points = Array.from(text);
    const masked = [];
    let at = 0;
    for (const point of points) {
        masked.push(code.slice(at, at + point.length) !== point);
        at += point.length;
    }
    const { startChars, partChars } = identifierTables(points);
    const keys = [...standIns.keys()];
    const names = keys.map(name => Array.from(name));
    const index = new Map(keys.map((name, place) => [name, place]));
    const replaced = toStandInPoints(points, masked, startChars, partChars, names, index, [...standIns.values()].map(standIn => Array.from(standIn)));
    return replaced.join("");
}
/** `text` with each stand-in replaced by the identifier it stands for. */
function fromStandIns(text, standIns) {
    const points = Array.from(text);
    const names = [...standIns.keys()].map(name => Array.from(name));
    const { partChars } = identifierTables([...points, ...names.flat()]);
    return readBack(points, partChars, names, [...standIns.values()].map(standIn => Array.from(standIn))).join("");
}
return { asciiStandIns, toStandIns, fromStandIns };
})();

// vir-rules.ts
const module_backends_verus_vir_rules = (() => {
/**
 * The decisions of the VIR log reader, as plain functions of text with no regular expression, so each is proved as
 * written: where one top-level form of the log starts and ends, which tokens it holds and how deep each sits, what a
 * quoted string's escapes stand for, and how a path splits into its crate and segments. verus/vir.ts builds the log's
 * nodes from them and words their refusals.
 */
/** Whether `c` is a character Verus writes between the log's tokens: a space, a newline, a tab or a carriage return. */
//@ pure
function isVirBlank(c) {
    // Note: the rule itself, so a caller's proof can apply it to the value it calls it with.
    //@ ensures \result === isVirBlank(c)
    return c === " " || c === "\n" || c === "\t" || c === "\r";
}
/** Whether `c` ends an atom: a parenthesis, a quote, or a character JavaScript's `\s` matches. */
//@ pure
function endsAtom(c) {
    // Note: the rule itself, so a caller's proof can apply it to the value it calls it with.
    //@ ensures \result === endsAtom(c)
    return c === "(" || c === ")" || c === "\"" || " \t\n\u000b\u000c\r\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff".indexOf(c) >= 0;
}
/** Whether `c` is a control character, U+0000 to U+001F or U+007F to U+009F, which Verus never writes outside a string. */
//@ pure
function isControl(c) {
    // Note: the rule itself, so a caller's proof can apply it to the value it calls it with.
    //@ ensures \result === isControl(c)
    return "\u0000\u0001\u0002\u0003\u0004\u0005\u0006\u0007\u0008\u0009\u000a\u000b\u000c\u000d\u000e\u000f\u0010\u0011\u0012\u0013\u0014\u0015\u0016\u0017\u0018\u0019\u001a\u001b\u001c\u001d\u001e\u001f\u007f\u0080\u0081\u0082\u0083\u0084\u0085\u0086\u0087\u0088\u0089\u008a\u008b\u008c\u008d\u008e\u008f\u0090\u0091\u0092\u0093\u0094\u0095\u0096\u0097\u0098\u0099\u009a\u009b\u009c\u009d\u009e\u009f".indexOf(c) >= 0;
}
/** Whether `c` is printable ASCII, U+0020 to U+007E: the only characters Verus writes inside a string unescaped. */
//@ pure
function isPrintable(c) {
    // Note: the rule itself, so a caller's proof can apply it to the value it calls it with.
    //@ ensures \result === isPrintable(c)
    return c.length === 1 && " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~".indexOf(c) >= 0;
}
/** The position `at`. */
function virStop(at) {
    //@ type at nat
    //@ ensures \result.at === at
    return { at };
}
/** Where an atom that starts at `start` ends: the first character from `start` on that ends an atom, or the text's end. */
function atomEnd(text, start) {
    //@ type start nat
    //@ type end nat
    //@ requires start <= text.length
    //@ ensures start <= \result.at && \result.at <= text.length
    //@ ensures forall(p: nat, start <= p && p < \result.at ==> !endsAtom(text.slice(p, p + 1)))
    //@ ensures \result.at === text.length || endsAtom(text.slice(\result.at, \result.at + 1))
    let end = start;
    let found = false;
    while (!found && end < text.length) {
        //@ invariant start <= end && end <= text.length
        //@ invariant forall(p: nat, start <= p && p < end ==> !endsAtom(text.slice(p, p + 1)))
        //@ invariant found ==> endsAtom(text.slice(end, end + 1))
        //@ decreases text.length - end + (found ? 0 : 1)
        if (endsAtom(text.slice(end, end + 1)))
            found = true;
        else
            end = end + 1;
    }
    return virStop(end);
}
/** The first position from `start` to `end` that holds a control character, or `end` when none does. */
function firstControl(text, start, end) {
    //@ type start nat
    //@ type end nat
    //@ type at nat
    //@ requires start <= end && end <= text.length
    //@ ensures start <= \result.at && \result.at <= end
    //@ ensures forall(p: nat, start <= p && p < \result.at ==> !isControl(text.slice(p, p + 1)))
    //@ ensures \result.at === end || isControl(text.slice(\result.at, \result.at + 1))
    let at = start;
    let found = false;
    while (!found && at < end) {
        //@ invariant start <= at && at <= end
        //@ invariant forall(p: nat, start <= p && p < at ==> !isControl(text.slice(p, p + 1)))
        //@ invariant found ==> isControl(text.slice(at, at + 1))
        //@ decreases end - at + (found ? 0 : 1)
        if (isControl(text.slice(at, at + 1)))
            found = true;
        else
            at = at + 1;
    }
    return virStop(at);
}
/**
 * Where reading the quoted string whose text starts at `at` stops, as Verus's printer writes a string: at the first
 * quote no backslash escapes, at the first character no backslash escapes that isn't printable ASCII, or at the text's
 * end. A backslash escapes the character after it, unless a backslash escapes the backslash; `escaped` says whether one
 * escapes the character at `at`.
 */
//@ pure
function stringStop(text, at, escaped) {
    //@ type at nat
    //@ decreases text.length - at
    if (at >= text.length)
        return text.length;
    const c = text.slice(at, at + 1);
    if (!escaped && (c === "\"" || !isPrintable(c)))
        return at;
    return stringStop(text, at + 1, c === "\\" && !escaped);
}
/** The scan of the string whose quote is at `open`. */
function scanVirString(text, open) {
    //@ type open nat
    //@ type at nat
    //@ requires open < text.length && text.slice(open, open + 1) === "\""
    // Reading a string stops at the first quote no backslash escapes, at the first character no backslash escapes that isn't printable ASCII, or at the text's end, and says which of the three it stopped at.
    //@ ensures \result.close === stringStop(text, open + 1, false)
    //@ ensures \result.closed <==> (\result.close < text.length && text.slice(\result.close, \result.close + 1) === "\"")
    //@ ensures \result.printable <==> (\result.close === text.length || isPrintable(text.slice(\result.close, \result.close + 1)))
    let backslash = false;
    let stop = false;
    let at = open + 1;
    while (!stop && at < text.length) {
        //@ invariant open < at && at <= text.length
        //@ invariant !stop ==> stringStop(text, open + 1, false) === stringStop(text, at, backslash)
        //@ invariant stop ==> stringStop(text, open + 1, false) === at && at < text.length
        //@ decreases text.length - at + (stop ? 0 : 1)
        const c = text.slice(at, at + 1);
        if (!backslash && (c === "\"" || !isPrintable(c)))
            stop = true;
        else {
            backslash = c === "\\" && !backslash;
            at = at + 1;
        }
    }
    const last = text.slice(at, at + 1);
    return { close: at, closed: at < text.length && last === "\"", printable: at === text.length || isPrintable(last) };
}
/** The value of a hexadecimal digit, in either case, or 16 for any other character. */
//@ pure
function hexDigit(c) {
    // Note: the rule itself, so a caller's proof can apply it to the value it calls it with.
    //@ ensures \result === hexDigit(c)
    //@ ensures 0 <= \result && \result <= 16
    //@ ensures \result < 16 <==> (c.length === 1 && ("0123456789abcdef".indexOf(c) >= 0 || "0123456789ABCDEF".indexOf(c) >= 0))
    // A hexadecimal digit's value is its place among 0 to 9 and then a to f, or A to F.
    //@ ensures \result < 16 ==> "0123456789abcdef".slice(\result, \result + 1) === c || "0123456789ABCDEF".slice(\result, \result + 1) === c
    if (c.length !== 1)
        return 16;
    const lower = "0123456789abcdef".indexOf(c);
    if (lower >= 0)
        return lower;
    const upper = "0123456789ABCDEF".indexOf(c);
    if (upper >= 0)
        return upper;
    return 16;
}
/** Where the run of hexadecimal digits that starts at `from` in `raw` ends. */
//@ pure
function hexRunEnd(raw, from) {
    //@ type from nat
    //@ type \result nat
    //@ decreases raw.length - from
    if (from >= raw.length || hexDigit(raw.slice(from, from + 1)) === 16)
        return from;
    return hexRunEnd(raw, from + 1);
}
/**
 * The value of the hexadecimal digits of `raw` from `from` to `to`, read from the left. Once it passes U+10FFFF the
 * digits after it are left unread, so it never grows past what a number holds exactly.
 */
//@ pure
function hexValue(raw, from, to) {
    //@ type from nat
    //@ type to nat
    //@ decreases to
    if (to <= from)
        return 0;
    const high = hexValue(raw, from, to - 1);
    if (high > 1114111)
        return high;
    return high * 16 + hexDigit(raw.slice(to - 1, to));
}
/**
 * The escapes of `raw` read from its character `at` on, as `VirEscapes` says, after the pieces `texts` and `codes` and
 * the text `current` read before it.
 */
//@ pure
function escapesFrom(raw, at, current, texts, codes) {
    //@ type at nat
    //@ decreases raw.length - at
    if (at >= raw.length)
        return { ok: true, texts: [...texts, current], codes };
    const c = raw.slice(at, at + 1);
    if (c !== "\\")
        return escapesFrom(raw, at + 1, current + c, texts, codes);
    const next = raw.slice(at + 1, at + 2);
    if (next === "\\")
        return escapesFrom(raw, at + 2, current + "\\", texts, codes);
    if (next === "n")
        return escapesFrom(raw, at + 2, current + "\n", texts, codes);
    if (next === "u" && raw.slice(at + 2, at + 3) === "{") {
        const close = hexRunEnd(raw, at + 3);
        const code = hexValue(raw, at + 3, close);
        if (close > at + 3 && raw.slice(close, close + 1) === "}" && code <= 1114111 && !(55296 <= code && code <= 57343)) {
            return escapesFrom(raw, close + 1, "", [...texts, current], [...codes, code]);
        }
    }
    return { ok: false, texts: [], codes: [] };
}
/** The escapes of `raw` read, as `VirEscapes` says. */
function readVirEscapes(raw) {
    //@ type at nat
    //@ type close nat
    // A string with no backslash reads back as exactly its text.
    //@ ensures \result.ok ==> \result.texts.length === \result.codes.length + 1
    //@ ensures \result.ok ==> forall(k: nat, k < \result.codes.length ==> 0 <= \result.codes[k] && \result.codes[k] <= 1114111 && !(55296 <= \result.codes[k] && \result.codes[k] <= 57343))
    //@ ensures raw.indexOf("\\") < 0 ==> \result.ok && \result.texts.length === 1 && \result.texts[0] === raw && \result.codes.length === 0
    // A string's escapes read as Verus writes them: \\ is a backslash, \n a newline and \u{…} the character of that hexadecimal code, and a string with any other escape is refused.
    //@ ensures \result === escapesFrom(raw, 0, "", [], [])
    const texts = [];
    const codes = [];
    let current = "";
    let ok = true;
    let at = 0;
    while (ok && at < raw.length) {
        //@ invariant at <= raw.length
        //@ invariant texts.length === codes.length
        //@ invariant forall(k: nat, k < codes.length ==> 0 <= codes[k] && codes[k] <= 1114111 && !(55296 <= codes[k] && codes[k] <= 57343))
        //@ invariant raw.indexOf("\\") < 0 ==> ok && codes.length === 0 && current === raw.slice(0, at)
        //@ invariant ok ==> escapesFrom(raw, at, current, texts, codes) === escapesFrom(raw, 0, "", [], [])
        //@ invariant !ok ==> !escapesFrom(raw, 0, "", [], []).ok && escapesFrom(raw, 0, "", [], []).texts.length === 0 && escapesFrom(raw, 0, "", [], []).codes.length === 0
        //@ decreases raw.length - at + (ok ? 1 : 0)
        const c = raw.slice(at, at + 1);
        if (c !== "\\") {
            current = current + c;
            at = at + 1;
        }
        else {
            const next = raw.slice(at + 1, at + 2);
            if (next === "\\") {
                current = current + "\\";
                at = at + 2;
            }
            else if (next === "n") {
                current = current + "\n";
                at = at + 2;
            }
            else if (next === "u" && raw.slice(at + 2, at + 3) === "{") {
                let close = at + 3;
                let code = 0;
                let more = true;
                while (more && close < raw.length) {
                    //@ invariant at + 3 <= close && close <= raw.length
                    //@ invariant 0 <= code
                    //@ invariant code === hexValue(raw, at + 3, close)
                    //@ invariant more ==> hexRunEnd(raw, at + 3) === hexRunEnd(raw, close)
                    //@ invariant !more ==> hexRunEnd(raw, at + 3) === close
                    //@ decreases raw.length - close + (more ? 1 : 0)
                    const digit = hexDigit(raw.slice(close, close + 1));
                    if (digit === 16)
                        more = false;
                    else {
                        if (code <= 1114111)
                            code = code * 16 + digit;
                        close = close + 1;
                    }
                }
                if (close === at + 3 || raw.slice(close, close + 1) !== "}" || code > 1114111 || (55296 <= code && code <= 57343))
                    ok = false;
                else {
                    texts.push(current);
                    codes.push(code);
                    current = "";
                    at = close + 1;
                }
            }
            else
                ok = false;
        }
    }
    if (!ok)
        return { ok: false, texts: [], codes: [] };
    texts.push(current);
    return { ok: true, texts, codes };
}
/** A step. */
function virStep(kind, end, depth, problem, bad) {
    //@ type end nat
    //@ type depth nat
    //@ type bad nat
    //@ ensures \result.kind === kind && \result.end === end && \result.depth === depth && \result.problem === problem && \result.bad === bad
    return { kind, end, depth, problem, bad };
}
/** What reading `text` at `at`, `depth` lists deep, finds, as `VirStep` says. */
function readToken(text, at, depth) {
    //@ type at nat
    //@ type depth nat
    //@ requires at < text.length
    //@ ensures \result.problem === "" || \result.problem === "unbalanced" || \result.problem === "string-char" || \result.problem === "string-end" || \result.problem === "atom-char"
    //@ ensures \result.problem === "" ==> \result.kind === "blank" || \result.kind === "(" || \result.kind === ")" || \result.kind === "atom" || \result.kind === "str"
    //@ ensures \result.problem === "" && \result.kind === "blank" ==> isVirBlank(text.slice(at, at + 1))
    //@ ensures \result.problem === "" && \result.kind !== "blank" ==> at < \result.end && \result.end <= text.length
    //@ ensures \result.problem === "" && \result.kind === "(" ==> text.slice(at, at + 1) === "(" && \result.end === at + 1 && \result.depth === depth + 1
    //@ ensures \result.problem === "" && \result.kind === ")" ==> text.slice(at, at + 1) === ")" && \result.end === at + 1 && \result.depth + 1 === depth
    //@ ensures \result.problem === "" && \result.kind === "str" ==> text.slice(at, at + 1) === "\"" && \result.end === stringStop(text, at + 1, false) + 1 && \result.end <= text.length && text.slice(\result.end - 1, \result.end) === "\"" && \result.depth === depth
    //@ ensures \result.problem === "" && \result.kind === "atom" ==> forall(p: nat, at <= p && p < \result.end ==> !endsAtom(text.slice(p, p + 1)) && !isControl(text.slice(p, p + 1))) && (\result.end === text.length || endsAtom(text.slice(\result.end, \result.end + 1))) && \result.depth === depth
    //@ ensures \result.problem === "unbalanced" ==> text.slice(at, at + 1) === ")" && depth === 0
    //@ ensures \result.problem === "string-char" ==> text.slice(at, at + 1) === "\"" && \result.bad === stringStop(text, at + 1, false) && \result.bad < text.length && !isPrintable(text.slice(\result.bad, \result.bad + 1))
    //@ ensures \result.problem === "string-end" ==> text.slice(at, at + 1) === "\"" && stringStop(text, at + 1, false) === text.length
    //@ ensures \result.problem === "atom-char" ==> at <= \result.bad && \result.bad < text.length && !isVirBlank(text.slice(at, at + 1)) && text.slice(at, at + 1) !== "(" && text.slice(at, at + 1) !== ")" && text.slice(at, at + 1) !== "\"" && forall(p: nat, at <= p && p < \result.bad ==> !endsAtom(text.slice(p, p + 1)) && !isControl(text.slice(p, p + 1))) && ((\result.bad === at && endsAtom(text.slice(\result.bad, \result.bad + 1))) || (isControl(text.slice(\result.bad, \result.bad + 1)) && !endsAtom(text.slice(\result.bad, \result.bad + 1))))
    //@ ensures \result.problem === "" && \result.kind === "blank" ==> \result.end === at + 1 && \result.depth === depth
    //@ ensures \result.problem !== "" ==> \result.kind === "" && \result.end === at && \result.depth === depth
    //@ ensures \result.problem !== "string-char" && \result.problem !== "atom-char" ==> \result.bad === 0
    const c = text.slice(at, at + 1);
    if (isVirBlank(c))
        return virStep("blank", at + 1, depth, "", 0);
    if (c === "(")
        return virStep("(", at + 1, depth + 1, "", 0);
    if (c === ")") {
        if (depth === 0)
            return virStep("", at, depth, "unbalanced", 0);
        return virStep(")", at + 1, depth - 1, "", 0);
    }
    if (c === "\"") {
        const scan = scanVirString(text, at);
        if (!scan.printable)
            return virStep("", at, depth, "string-char", scan.close);
        if (!scan.closed)
            return virStep("", at, depth, "string-end", 0);
        return virStep("str", scan.close + 1, depth, "", 0);
    }
    const atom = atomEnd(text, at);
    const end = atom.at;
    const first = firstControl(text, at, end);
    const control = first.at;
    if (end === at)
        return virStep("", at, depth, "atom-char", at);
    if (control < end)
        return virStep("", at, depth, "atom-char", control);
    return virStep("atom", end, depth, "", 0);
}
/** The next top-level form of `text` from `start`, as `VirFormScan` says. */
function readVirForm(text, start) {
    //@ type start nat
    //@ type at nat
    //@ type depth nat
    //@ type where nat
    //@ type bad nat
    //@ requires start <= text.length
    //@ ensures start <= \result.next && \result.next <= text.length
    //@ ensures \result.starts.length === \result.kinds.length && \result.ends.length === \result.kinds.length && \result.depths.length === \result.kinds.length
    //@ ensures \result.problem === "" || \result.problem === "unbalanced" || \result.problem === "string-char" || \result.problem === "string-end" || \result.problem === "atom-char" || \result.problem === "unclosed"
    //@ ensures \result.problem === "" && \result.kinds.length === 0 ==> \result.next === text.length && forall(p: nat, start <= p && p < text.length ==> isVirBlank(text.slice(p, p + 1)))
    //@ ensures forall(k: nat, k < \result.kinds.length ==> start <= \result.starts[k] && \result.starts[k] < \result.ends[k] && \result.ends[k] <= \result.next)
    //@ ensures \result.kinds.length > 0 ==> forall(p: nat, start <= p && p < \result.starts[0] ==> isVirBlank(text.slice(p, p + 1)))
    //@ ensures \result.kinds.length > 0 ==> forall(p: nat, \result.ends[\result.kinds.length - 1] <= p && p < \result.next ==> isVirBlank(text.slice(p, p + 1)))
    //@ ensures \result.kinds.length === 0 ==> forall(p: nat, start <= p && p < \result.next ==> isVirBlank(text.slice(p, p + 1)))
    //@ ensures forall(k: nat, k + 1 < \result.kinds.length ==> \result.ends[k] <= \result.starts[k + 1] && forall(p: nat, \result.ends[k] <= p && p < \result.starts[k + 1] ==> isVirBlank(text.slice(p, p + 1))))
    //@ ensures \result.problem === "" && \result.kinds.length > 0 ==> \result.next === \result.ends[\result.kinds.length - 1]
    // Every form the VIR reader reads with no problem spans balanced parentheses: it closes each list it opens, closes none it didn't, and holds only blanks between its tokens.
    //@ ensures \result.kinds.length > 0 ==> \result.kinds[0] !== ")" && (\result.kinds[0] === "(" ==> \result.depths[0] === 1) && (\result.kinds[0] !== "(" ==> \result.depths[0] === 0)
    //@ ensures forall(k: nat, k + 1 < \result.kinds.length ==> (\result.kinds[k + 1] === "(" ==> \result.depths[k + 1] === \result.depths[k] + 1) && (\result.kinds[k + 1] === ")" ==> \result.depths[k + 1] + 1 === \result.depths[k]) && ((\result.kinds[k + 1] === "atom" || \result.kinds[k + 1] === "str") ==> \result.depths[k + 1] === \result.depths[k]))
    //@ ensures forall(k: nat, k + 1 < \result.kinds.length ==> \result.depths[k] > 0)
    //@ ensures \result.problem === "" && \result.kinds.length > 0 ==> \result.depths[\result.kinds.length - 1] === 0
    //@ ensures \result.problem === "unclosed" ==> \result.next === text.length && \result.kinds.length > 0 && \result.depths[\result.kinds.length - 1] > 0
    // The VIR reader refuses a form where it stops reading: at a ) closing no list, at a string's first character Verus writes escaped or at its missing end, and at an atom's first character no atom holds.
    //@ ensures \result.problem === "unbalanced" ==> \result.kinds.length === 0 && start <= \result.at && \result.at < text.length && text.slice(\result.at, \result.at + 1) === ")" && forall(p: nat, start <= p && p < \result.at ==> isVirBlank(text.slice(p, p + 1)))
    //@ ensures \result.problem === "string-char" ==> \result.at < text.length && text.slice(\result.at, \result.at + 1) === "\"" && \result.bad === stringStop(text, \result.at + 1, false) && \result.bad < text.length && !isPrintable(text.slice(\result.bad, \result.bad + 1))
    //@ ensures \result.problem === "string-end" ==> \result.at < text.length && text.slice(\result.at, \result.at + 1) === "\"" && stringStop(text, \result.at + 1, false) === text.length
    //@ ensures \result.problem === "atom-char" ==> \result.at <= \result.bad && \result.bad < text.length && !isVirBlank(text.slice(\result.at, \result.at + 1)) && text.slice(\result.at, \result.at + 1) !== "(" && text.slice(\result.at, \result.at + 1) !== ")" && text.slice(\result.at, \result.at + 1) !== "\"" && forall(p: nat, \result.at <= p && p < \result.bad ==> !endsAtom(text.slice(p, p + 1)) && !isControl(text.slice(p, p + 1))) && ((\result.bad === \result.at && endsAtom(text.slice(\result.bad, \result.bad + 1))) || (isControl(text.slice(\result.bad, \result.bad + 1)) && !endsAtom(text.slice(\result.bad, \result.bad + 1))))
    //@ ensures \result.problem !== "" && \result.problem !== "unclosed" ==> \result.next === \result.at
    //@ ensures forall(k: nat, k < \result.kinds.length ==> \result.kinds[k] === "(" || \result.kinds[k] === ")" || \result.kinds[k] === "atom" || \result.kinds[k] === "str")
    //@ ensures forall(k: nat, k < \result.kinds.length && (\result.kinds[k] === "(" || \result.kinds[k] === ")") ==> \result.ends[k] === \result.starts[k] + 1 && text.slice(\result.starts[k], \result.ends[k]) === \result.kinds[k])
    //@ ensures forall(k: nat, k < \result.kinds.length && \result.kinds[k] === "str" ==> text.slice(\result.starts[k], \result.starts[k] + 1) === "\"" && forall(p: nat, p === \result.starts[k] + 1 ==> \result.ends[k] === stringStop(text, p, false) + 1) && \result.ends[k] <= text.length && text.slice(\result.ends[k] - 1, \result.ends[k]) === "\"")
    // Every atom the VIR reader reads is a whole run of the log's characters with no blank, parenthesis, quote or control character in it, read back exactly as the log wrote it.
    //@ ensures forall(k: nat, k < \result.kinds.length && \result.kinds[k] === "atom" ==> forall(p: nat, \result.starts[k] <= p && p < \result.ends[k] ==> !endsAtom(text.slice(p, p + 1)) && !isControl(text.slice(p, p + 1))))
    //@ ensures forall(k: nat, k < \result.kinds.length && \result.kinds[k] === "atom" ==> \result.ends[k] === text.length || endsAtom(text.slice(\result.ends[k], \result.ends[k] + 1)))
    //@ ensures \result.problem === "" || \result.problem === "unclosed" ==> \result.at === 0
    //@ ensures \result.problem !== "string-char" && \result.problem !== "atom-char" ==> \result.bad === 0
    const kinds = [];
    const starts = [];
    const ends = [];
    const depths = [];
    let depth = 0;
    let at = start;
    let problem = "";
    let where = 0;
    let bad = 0;
    let done = false;
    while (!done && at < text.length) {
        //@ invariant start <= at && at <= text.length
        //@ invariant starts.length === kinds.length && ends.length === kinds.length && depths.length === kinds.length
        //@ invariant problem === "" || problem === "unbalanced" || problem === "string-char" || problem === "string-end" || problem === "atom-char"
        //@ invariant problem !== "" ==> done
        //@ invariant done && problem === "" ==> kinds.length > 0 && depths[kinds.length - 1] === 0 && at === ends[kinds.length - 1]
        //@ invariant (kinds.length === 0 ==> depth === 0) && (kinds.length > 0 ==> depth === depths[kinds.length - 1])
        //@ invariant !done && kinds.length > 0 ==> depth > 0
        //@ invariant kinds.length === 0 ==> forall(p: nat, start <= p && p < at ==> isVirBlank(text.slice(p, p + 1)))
        //@ invariant kinds.length > 0 ==> ends[kinds.length - 1] <= at && forall(p: nat, ends[kinds.length - 1] <= p && p < at ==> isVirBlank(text.slice(p, p + 1)))
        //@ invariant forall(k: nat, k < kinds.length ==> start <= starts[k] && starts[k] < ends[k] && ends[k] <= at)
        //@ invariant kinds.length > 0 ==> forall(p: nat, start <= p && p < starts[0] ==> isVirBlank(text.slice(p, p + 1)))
        //@ invariant forall(k: nat, k + 1 < kinds.length ==> ends[k] <= starts[k + 1] && forall(p: nat, ends[k] <= p && p < starts[k + 1] ==> isVirBlank(text.slice(p, p + 1))))
        //@ invariant kinds.length > 0 ==> kinds[0] !== ")" && (kinds[0] === "(" ==> depths[0] === 1) && (kinds[0] !== "(" ==> depths[0] === 0)
        //@ invariant forall(k: nat, k + 1 < kinds.length ==> (kinds[k + 1] === "(" ==> depths[k + 1] === depths[k] + 1) && (kinds[k + 1] === ")" ==> depths[k + 1] + 1 === depths[k]) && ((kinds[k + 1] === "atom" || kinds[k + 1] === "str") ==> depths[k + 1] === depths[k]))
        //@ invariant forall(k: nat, k + 1 < kinds.length ==> depths[k] > 0)
        //@ invariant forall(k: nat, k < kinds.length ==> kinds[k] === "(" || kinds[k] === ")" || kinds[k] === "atom" || kinds[k] === "str")
        //@ invariant forall(k: nat, k < kinds.length && (kinds[k] === "(" || kinds[k] === ")") ==> ends[k] === starts[k] + 1 && text.slice(starts[k], ends[k]) === kinds[k])
        //@ invariant forall(k: nat, k < kinds.length && kinds[k] === "str" ==> text.slice(starts[k], starts[k] + 1) === "\"" && forall(p: nat, p === starts[k] + 1 ==> ends[k] === stringStop(text, p, false) + 1) && ends[k] <= text.length && text.slice(ends[k] - 1, ends[k]) === "\"")
        //@ invariant forall(k: nat, k < kinds.length && kinds[k] === "atom" ==> forall(p: nat, starts[k] <= p && p < ends[k] ==> !endsAtom(text.slice(p, p + 1)) && !isControl(text.slice(p, p + 1))))
        //@ invariant forall(k: nat, k < kinds.length && kinds[k] === "atom" ==> ends[k] === text.length || endsAtom(text.slice(ends[k], ends[k] + 1)))
        //@ invariant problem === "unbalanced" ==> kinds.length === 0 && start <= where && where < text.length && text.slice(where, where + 1) === ")" && forall(p: nat, start <= p && p < where ==> isVirBlank(text.slice(p, p + 1)))
        //@ invariant problem === "string-char" ==> where < text.length && text.slice(where, where + 1) === "\"" && bad === stringStop(text, where + 1, false) && bad < text.length && !isPrintable(text.slice(bad, bad + 1))
        //@ invariant problem === "string-end" ==> where < text.length && text.slice(where, where + 1) === "\"" && stringStop(text, where + 1, false) === text.length
        //@ invariant problem === "atom-char" ==> where <= bad && bad < text.length && !isVirBlank(text.slice(where, where + 1)) && text.slice(where, where + 1) !== "(" && text.slice(where, where + 1) !== ")" && text.slice(where, where + 1) !== "\"" && forall(p: nat, where <= p && p < bad ==> !endsAtom(text.slice(p, p + 1)) && !isControl(text.slice(p, p + 1))) && ((bad === where && endsAtom(text.slice(bad, bad + 1))) || (isControl(text.slice(bad, bad + 1)) && !endsAtom(text.slice(bad, bad + 1))))
        //@ invariant problem !== "" ==> at === where
        //@ invariant problem === "" ==> where === 0
        //@ invariant problem !== "string-char" && problem !== "atom-char" ==> bad === 0
        //@ decreases text.length - at + (done ? 0 : 1)
        const step = readToken(text, at, depth);
        if (step.problem !== "") {
            problem = step.problem;
            where = at;
            bad = step.bad;
            done = true;
        }
        else if (step.kind === "blank") {
            at = at + 1;
        }
        else {
            depth = step.depth;
            kinds.push(step.kind);
            starts.push(at);
            ends.push(step.end);
            depths.push(depth);
            at = step.end;
            done = depth === 0;
        }
    }
    if (problem === "" && depth > 0)
        problem = "unclosed";
    return { kinds, starts, ends, depths, next: at, problem, at: where, bad };
}
/** Whether `c` is one decimal digit. */
//@ pure
function isDecimalDigit(c) {
    // Note: the rule itself, so a caller's proof can apply it to the value it calls it with.
    //@ ensures \result === isDecimalDigit(c)
    return c.length === 1 && "0123456789".indexOf(c) >= 0;
}
/** Where the run of decimal digits that starts at `from` in `text` ends. */
//@ pure
function digitRunEnd(text, from) {
    //@ type from nat
    //@ decreases text.length - from
    if (from >= text.length || !isDecimalDigit(text.slice(from, from + 1)))
        return from;
    return digitRunEnd(text, from + 1);
}
/** Where the run of decimal digits that starts at `from` in `text` ends, as `digitRunEnd` says. */
function digitRun(text, from) {
    //@ type from nat
    //@ type at nat
    //@ ensures \result.at === digitRunEnd(text, from)
    let at = from;
    let more = true;
    while (more && at < text.length) {
        //@ invariant from <= at
        //@ invariant more ==> digitRunEnd(text, from) === digitRunEnd(text, at)
        //@ invariant !more ==> digitRunEnd(text, from) === at
        //@ decreases text.length - at + (more ? 1 : 0)
        if (isDecimalDigit(text.slice(at, at + 1)))
            at = at + 1;
        else
            more = false;
    }
    return virStop(at);
}
/** Whether `text` starts with `head`. */
//@ pure
function startsWithText(text, head) {
    return text.slice(0, head.length) === head;
}
/** A segment read. */
function segmentRead(kind, type, digits, name, foreign) {
    //@ ensures \result.kind === kind && \result.type === type && \result.digits === digits && \result.name === name && \result.foreign === foreign
    return { kind, type, digits, name, foreign };
}
/** The mark a segment's text starts with, as the shape of a name or a segment with no name, or `""` for none. */
//@ pure
function markOf(text) {
    // Note: the rule itself, so a caller's proof can apply it to the value it calls it with.
    //@ ensures \result === markOf(text)
    if (startsWithText(text, "t%"))
        return "t%";
    if (startsWithText(text, "tdis%"))
        return "tdis%";
    if (startsWithText(text, "vdis%"))
        return "vdis%";
    if (startsWithText(text, "ctor%"))
        return "ctor%";
    if (startsWithText(text, "impl&%"))
        return "impl&%";
    if (startsWithText(text, "foreign_mod%"))
        return "foreign_mod%";
    if (startsWithText(text, "opaque%"))
        return "opaque%";
    if (startsWithText(text, "closure%"))
        return "closure%";
    if (startsWithText(text, "anon_const%"))
        return "anon_const%";
    return "";
}
/** Whether `mark` is the mark of a segment with no name that ends in its number: `impl&%`, `foreign_mod%`, `opaque%`, `closure%` or `anon_const%`. */
//@ pure
function isNumberedMark(mark) {
    // Note: the rule itself, so a caller's proof can apply it to the value it calls it with.
    //@ ensures \result === isNumberedMark(mark)
    return mark === "impl&%" || mark === "foreign_mod%" || mark === "opaque%" || mark === "closure%" || mark === "anon_const%";
}
/** How `segment` reads, as `VirSegmentRead` says. */
function readVirSegment(segment) {
    //@ ensures \result.kind === "name" || \result.kind === "unnamed" || \result.kind === "bad"
    // A segment of a VIR path reads back as written: its mark, disambiguator and name rejoin to its text, and a text that starts with a mark is read as that mark's shape or refused, never as a plain name.
    //@ ensures \result.kind === "name" && \result.type && \result.digits === "" ==> segment === "t%" + \result.name
    //@ ensures \result.kind === "name" && \result.digits !== "" ==> segment === (\result.type ? "tdis%" : "vdis%") + \result.digits + "%" + \result.name
    //@ ensures \result.kind === "name" && !\result.type && \result.digits === "" ==> segment === \result.name && markOf(segment) === ""
    //@ ensures \result.kind === "unnamed" ==> \result.name === segment && markOf(segment) !== "" && markOf(segment) !== "t%" && markOf(segment) !== "tdis%" && markOf(segment) !== "vdis%"
    //@ ensures segment === "" ==> \result.kind === "bad"
    //@ ensures markOf(segment) === "" && segment !== "" ==> \result.kind === "name" && !\result.type && \result.digits === "" && \result.name === segment
    //@ ensures markOf(segment) === "t%" ==> (segment.length > 2 ==> \result.kind === "name" && \result.type && \result.digits === "" && \result.name === segment.slice(2, segment.length)) && (segment.length <= 2 ==> \result.kind === "bad")
    // A disambiguated name is its mark, then digits with no leading zero, then %, then a name that isn't empty.
    //@ ensures (markOf(segment) === "tdis%" || markOf(segment) === "vdis%") ==> (\result.kind === "name" <==> (digitRunEnd(segment, 5) > 5 && segment.slice(5, 6) !== "0" && segment.slice(digitRunEnd(segment, 5), digitRunEnd(segment, 5) + 1) === "%" && digitRunEnd(segment, 5) + 1 < segment.length)) && \result.kind !== "unnamed"
    //@ ensures (markOf(segment) === "tdis%" || markOf(segment) === "vdis%") && \result.kind === "name" ==> (\result.type <==> markOf(segment) === "tdis%") && \result.digits === segment.slice(5, digitRunEnd(segment, 5)) && \result.name === segment.slice(digitRunEnd(segment, 5) + 1, segment.length)
    // A segment with no name is ctor% with digits that have no leading zero, or none, or another mark with digits after it, and nothing else.
    //@ ensures markOf(segment) === "ctor%" ==> (\result.kind === "unnamed" <==> (segment.slice(5, 6) !== "0" && digitRunEnd(segment, 5) === segment.length)) && \result.kind !== "name"
    //@ ensures isNumberedMark(markOf(segment)) ==> (\result.kind === "unnamed" <==> (segment.length > markOf(segment).length && digitRunEnd(segment, markOf(segment).length) === segment.length)) && \result.kind !== "name"
    //@ ensures \result.kind === "unnamed" ==> (\result.foreign <==> markOf(segment) === "foreign_mod%")
    // A segment that isn't a name has no namespace and no disambiguator and keeps its text, and only a foreign block's is foreign.
    //@ ensures \result.kind !== "unnamed" ==> !\result.foreign
    //@ ensures \result.kind !== "name" ==> !\result.type && \result.digits === "" && \result.name === segment
    const mark = markOf(segment);
    if (mark === "t%" && segment.length > 2)
        return segmentRead("name", true, "", segment.slice(2, segment.length), false);
    if (mark === "tdis%" || mark === "vdis%") {
        const disRun = digitRun(segment, 5);
        const end = disRun.at;
        if (end > 5 && segment.slice(5, 6) !== "0" && segment.slice(end, end + 1) === "%" && end + 1 < segment.length) {
            return segmentRead("name", mark === "tdis%", segment.slice(5, end), segment.slice(end + 1, segment.length), false);
        }
        return segmentRead("bad", false, "", segment, false);
    }
    if (mark === "ctor%" && segment.slice(5, 6) !== "0") {
        const ctorRun = digitRun(segment, 5);
        if (ctorRun.at === segment.length)
            return segmentRead("unnamed", false, "", segment, false);
    }
    if (isNumberedMark(mark) && segment.length > mark.length) {
        const numberRun = digitRun(segment, mark.length);
        if (numberRun.at === segment.length)
            return segmentRead("unnamed", false, "", segment, mark === "foreign_mod%");
    }
    if (segment === "" || mark !== "")
        return segmentRead("bad", false, "", segment, false);
    return segmentRead("name", false, "", segment, false);
}
/**
 * The segments of `rest` from its character `at` on, the current one begun at `from`, after `found`: `rest` cut at each
 * `::` from the left, as JavaScript's `split("::")` cuts it.
 */
//@ pure
function segmentsFrom(rest, at, from, found) {
    //@ type at nat
    //@ type from nat
    //@ decreases rest.length - at
    if (at >= rest.length)
        return [...found, rest.slice(from, rest.length)];
    if (rest.slice(at, at + 2) === "::")
        return segmentsFrom(rest, at + 2, at + 2, [...found, rest.slice(from, at)]);
    return segmentsFrom(rest, at + 1, from, found);
}
/** The first `n` segments joined by `::`. */
//@ pure
function joinSegments(segments, n) {
    //@ type n nat
    //@ decreases n
    if (n === 0 || n > segments.length)
        return "";
    if (n === 1)
        return segments[0];
    return joinSegments(segments, n - 1) + "::" + segments[n - 1];
}
/** The `::`-separated segments of `rest`, as `segmentsFrom` cuts them. */
function splitSegments(rest) {
    //@ type at nat
    //@ type from nat
    //@ ensures \result === segmentsFrom(rest, 0, 0, [])
    const segments = [];
    let at = 0;
    let from = 0;
    while (at < rest.length) {
        //@ invariant from <= at
        //@ invariant segmentsFrom(rest, at, from, segments) === segmentsFrom(rest, 0, 0, [])
        //@ decreases rest.length - at
        if (rest.slice(at, at + 2) === "::") {
            segments.push(rest.slice(from, at));
            at = at + 2;
            from = at;
        }
        else
            at = at + 1;
    }
    segments.push(rest.slice(from, rest.length));
    return segments;
}
/** The parts of the path `text`, as `VirPathParts` says. */
function readVirPathParts(text) {
    //@ ensures \result.crate <==> text.indexOf("::") > 0
    //@ ensures \result.crate ==> \result.krate === text.slice(0, text.indexOf("::"))
    //@ ensures \result.crate ==> (\result.segments.length === 0 <==> text.indexOf("::") + 2 === text.length)
    //@ ensures \result.crate && \result.segments.length > 0 ==> \result.segments === segmentsFrom(text.slice(text.indexOf("::") + 2, text.length), 0, 0, [])
    // A VIR path reads back as written: its crate, the text before its first ::, and its segments rejoin to it.
    //@ ensures \result.crate && \result.segments.length === 0 ==> text === \result.krate + "::"
    //@ ensures \result.crate && \result.segments.length > 0 ==> text === \result.krate + "::" + joinSegments(\result.segments, \result.segments.length)
    //@ ensures !\result.crate ==> \result.krate === "" && \result.segments.length === 0
    const at = text.indexOf("::");
    if (at <= 0)
        return { crate: false, krate: "", segments: [] };
    const rest = text.slice(at + 2, text.length);
    if (rest === "")
        return { crate: true, krate: text.slice(0, at), segments: [] };
    const segments = splitSegments(rest);
    return { crate: true, krate: text.slice(0, at), segments };
}
// The spot functions: exact answers, each proved from the contracts above alone, and each run by vir-rules.test.ts. They
// sit here, beside the helpers their contracts name: lsc 0.6.6 writes an imported function's contract into another
// module with those helpers unqualified and without their module, so a spot in vir-rules.test.ts can't build.
// pdd_spot: an atom at the top of the log is one form, read whole.
//@ ensures \result.problem === "" && \result.next === 1 && \result.kinds.length === 1 && \result.at === 0 && \result.bad === 0
function spotTopAtom() {
    return readVirForm("a", 0);
}
// pdd_spot: an atom ends at the blank after it.
//@ ensures \result.at === 1
function spotAtomEnd() {
    return atomEnd("a b", 0);
}
// pdd_spot: only blanks left is no form and no problem.
//@ ensures \result.problem === "" && \result.kinds.length === 0 && \result.next === 2
function spotOnlyBlanks() {
    return readVirForm(" \n", 0);
}
// pdd_spot: a ) that closes no list is refused where it is.
//@ ensures \result.problem === "unbalanced" && \result.at === 1 && \result.bad === 0
function spotStrayClose() {
    return readVirForm(" )", 0);
}
// pdd_spot: what the reader finds in a ) that closes no list is that problem, and no form.
//@ ensures \result === "unbalanced"
function spotStrayCloseProblem() {
    const scan = readVirForm(" )", 0);
    return scan.problem;
}
// pdd_spot: a blank is one character long and leaves as many lists open as before it.
//@ ensures \result.problem === "" && \result.kind === "blank" && \result.end === 1 && \result.depth === 1 && \result.bad === 0
function spotBlankStep() {
    return readToken(" a", 0, 1);
}
// pdd_spot: reading stops at a ) that closes no list, where it is, with no token.
//@ ensures \result.problem === "unbalanced" && \result.kind === "" && \result.end === 1 && \result.depth === 0 && \result.bad === 0
function spotStrayCloseStep() {
    return readToken(" )", 1, 0);
}
// pdd_spot: what the reader finds in a vertical tab is a character no atom holds, never a blank.
//@ ensures \result === "atom-char"
function spotVerticalTabProblem() {
    const scan = readVirForm("\u000b", 0);
    return scan.problem;
}
// pdd_spot: a list the text ends inside is refused as never closed.
//@ ensures \result.problem === "unclosed" && \result.next === 1 && \result.at === 0 && \result.bad === 0
function spotUnclosedForm() {
    return readVirForm("(", 0);
}
// pdd_spot: a string the text ends inside is refused where it opens.
//@ ensures \result.problem === "string-end" && \result.at === 0 && \result.bad === 0
function spotUnclosedString() {
    return readVirForm("\"ab", 0);
}
// pdd_spot: a raw newline inside a string, which Verus writes as \n, is refused where it is.
//@ ensures \result.problem === "string-char" && \result.at === 0 && \result.bad === 2
function spotRawNewlineInString() {
    return readVirForm("\"a\nb\"", 0);
}
// pdd_spot: a vertical tab, which JavaScript's \s matches and Verus never writes, is refused where it is, never skipped as a blank.
//@ ensures \result.problem === "atom-char" && \result.at === 0 && \result.bad === 0
function spotVerticalTab() {
    return readVirForm("\u000b", 0);
}
// pdd_spot: a tab after an atom, which is a control character and a blank, ends the atom and is never refused.
//@ ensures \result.problem === "" && \result.kinds.length === 1 && \result.next === 1
function spotTabAfterAtom() {
    return readVirForm("a\t", 0);
}
// pdd_spot: an atom that holds a control character is refused at that character.
//@ ensures \result.problem === "atom-char" && \result.at === 0 && \result.bad === 1
function spotControlInAtom() {
    return readVirForm("a\u0000b", 0);
}
// pdd_spot: an atom that holds a C1 control, here U+009B, which a terminal reads as the start of a sequence, is refused at that character.
//@ ensures \result.problem === "atom-char" && \result.at === 0 && \result.bad === 1
function spotC1ControlInAtom() {
    return readVirForm("a\u009bb", 0);
}
// pdd_spot: a quote a backslash escapes doesn't close the string, and a space is a character it holds as itself.
//@ ensures \result.close === 6 && \result.closed === true
function spotEscapedQuote() {
    return scanVirString("\"a \\\"b\"", 0);
}
// pdd_spot: a string with no backslash reads back as its text.
//@ ensures \result.ok === true && \result.texts.length === 1 && \result.texts[0] === "a b" && \result.codes.length === 0
function spotNoBackslash() {
    return readVirEscapes("a b");
}
// pdd_spot: \\ reads as a backslash, \n as a newline, and \u{…} as the character of its code, in either case.
//@ ensures \result.ok === true && \result.texts.length === 3 && \result.texts[0] === "a\\b\nc" && \result.texts[1] === "d" && \result.texts[2] === "" && \result.codes.length === 2 && \result.codes[0] === 74 && \result.codes[1] === 128512
function spotEscapes() {
    return readVirEscapes("a\\\\b\\nc\\u{4A}d\\u{1f600}");
}
// pdd_spot: \u{…} with the code of a surrogate, which is no character, is one Verus never writes, and refuses the whole string, with no pieces.
//@ ensures \result.ok === false && \result.texts.length === 0 && \result.codes.length === 0
function spotSurrogateEscape() {
    return readVirEscapes("a\\u{41}b\\u{d800}");
}
// pdd_spot: an uppercase hexadecimal digit has its lowercase one's value: B is 11.
//@ ensures \result === 11
function spotUppercaseDigit() {
    return hexDigit("B");
}
// pdd_spot: t%io is the name io in the type namespace.
//@ ensures \result.kind === "name" && \result.type === true && \result.digits === "" && \result.name === "io" && \result.foreign === false
function spotTypeName() {
    return readVirSegment("t%io");
}
// pdd_spot: t% with no name after it is one Verus never writes.
//@ ensures \result.kind === "bad" && \result.type === false && \result.digits === "" && \result.name === "t%" && \result.foreign === false
function spotTypeMarkAlone() {
    return readVirSegment("t%");
}
// pdd_spot: vdis%10%helper is the name helper in the value namespace, with rustc's disambiguator 10.
//@ ensures \result.kind === "name" && \result.type === false && \result.digits === "10" && \result.name === "helper"
function spotDisambiguated() {
    return readVirSegment("vdis%10%helper");
}
// pdd_spot: a disambiguator with a leading zero is one Verus never writes.
//@ ensures \result.kind === "bad"
function spotLeadingZero() {
    return readVirSegment("tdis%01%A");
}
// pdd_spot: ctor% with no number is a segment with no name.
//@ ensures \result.kind === "unnamed" && \result.name === "ctor%" && \result.foreign === false
function spotBareCtor() {
    return readVirSegment("ctor%");
}
// pdd_spot: impl&% with no number is one Verus never writes.
//@ ensures \result.kind === "bad"
function spotImplWithoutNumber() {
    return readVirSegment("impl&%");
}
// pdd_spot: a closure's segment has no name, and isn't foreign.
//@ ensures \result.kind === "unnamed" && \result.name === "closure%2" && \result.foreign === false
function spotClosure() {
    return readVirSegment("closure%2");
}
// pdd_spot: a foreign block's segment has no name, and is foreign.
//@ ensures \result.kind === "unnamed" && \result.name === "foreign_mod%3" && \result.foreign === true
function spotForeignBlock() {
    return readVirSegment("foreign_mod%3");
}
// pdd_spot: a name Verus makes for an item of its own, which holds % but starts with no mark, is a plain name.
//@ ensures \result.kind === "name" && \result.type === false && \result.digits === "" && \result.name === "clone_clause_autoderived%"
function spotOwnMarkName() {
    return readVirSegment("clone_clause_autoderived%");
}
// pdd_spot: a crate's root module is its name and ::, with no segment.
//@ ensures \result.crate === true && \result.krate === "increment" && \result.segments.length === 0
function spotRootModule() {
    return readVirPathParts("increment::");
}
// pdd_spot: a path splits into its crate and each segment.
//@ ensures \result.crate === true && \result.krate === "app" && \result.segments.length === 2 && \result.segments[0] === "t%io" && \result.segments[1] === "read_input"
function spotPathSegments() {
    return readVirPathParts("app::t%io::read_input");
}
// pdd_spot: three colons cut at the first two, as split("::") cuts them.
//@ ensures \result.crate === true && \result.krate === "a" && \result.segments.length === 1 && \result.segments[0] === ":b"
function spotTripleColon() {
    return readVirPathParts("a:::b");
}
// pdd_spot: a path with nothing before its first :: names no crate.
//@ ensures \result.crate === false && \result.krate === "" && \result.segments.length === 0
function spotNoCrate() {
    return readVirPathParts("::a");
}
return { isVirBlank, endsAtom, isControl, isPrintable, virStop, atomEnd, firstControl, stringStop, scanVirString, hexDigit, hexRunEnd, hexValue, escapesFrom, readVirEscapes, virStep, readToken, readVirForm, isDecimalDigit, digitRunEnd, digitRun, startsWithText, segmentRead, markOf, isNumberedMark, readVirSegment, segmentsFrom, joinSegments, splitSegments, readVirPathParts, spotTopAtom, spotAtomEnd, spotOnlyBlanks, spotStrayClose, spotStrayCloseProblem, spotBlankStep, spotStrayCloseStep, spotVerticalTabProblem, spotUnclosedForm, spotUnclosedString, spotRawNewlineInString, spotVerticalTab, spotTabAfterAtom, spotControlInAtom, spotC1ControlInAtom, spotEscapedQuote, spotNoBackslash, spotEscapes, spotSurrogateEscape, spotUppercaseDigit, spotTypeName, spotTypeMarkAlone, spotDisambiguated, spotLeadingZero, spotBareCtor, spotImplWithoutNumber, spotClosure, spotForeignBlock, spotOwnMarkName, spotRootModule, spotPathSegments, spotTripleColon, spotNoCrate };
})();

// vir.ts
const module_backends_verus_vir = (() => {
const { readVirEscapes, readVirForm, readVirPathParts, readVirSegment } = module_backends_verus_vir_rules;
const { printedText } = module_workflows_lib_printed_path;
/**
 * Reader for the VIR log Verus writes with `--log vir`, `crate.vir` in the log directory: the crate Verus verifies, as
 * Verus itself elaborated it, after macro expansion and name resolution, merged with the crates it imports, pruned,
 * and written once it passes `vir::well_formed`, where `--no-cheating` is checked, and before any SMT query. Every
 * function there has its fully resolved path (`increment::io::read_input`, see {@link readVirPath}), its mode, its typed
 * parameters, its requires and ensures as resolved expressions, its body as macros expanded it, and the attributes
 * Verus read; every `assume`, `admit` and `assume_` is an `AssertAssume` with `:is_assume true`, whatever macro wrote it,
 * and so is each `assume(has_resolved(…))` Verus's own resolution inference adds for a value that goes out of use,
 * which the reader sets apart (see inferredResolution) and the account checks with `--no-cheating`, since a macro can
 * write one that looks the same.
 *
 * The format is the derive-generated debug S-expression of `vir::ast`, an internal interface that changes with the
 * Verus release: this reader is written for the pinned release (`verusRelease`) and fails on anything that
 * doesn't look like it, a log with no closing `arch_word_bits` item (a partial write), an unbalanced or unterminated
 * form, a string escape or a path segment that release never writes, or a function that lacks a field the reader needs.
 */
class VirLogError extends Error {
}
/** The value of the quoted string of `text` from `start` to `end`, its escapes undone as readVirEscapes reads them, or undefined for an escape the pinned Verus never writes. */
function stringValue(text, start, end) {
    const { ok, texts, codes } = readVirEscapes(text.slice(start + 1, end - 1));
    if (!ok)
        return undefined;
    let value = texts[0];
    for (const [index, code] of codes.entries())
        value += String.fromCodePoint(code) + texts[index + 1];
    return value;
}
/** The refusal of the quoted string of `text` from `start` to `end`, whose escapes Verus never writes. */
const escapeProblem = (text, start, end) => new VirLogError(`the string at offset ${start} has an escape Verus never writes: ${printedText(text.slice(start, Math.min(end, start + 200)))}`);
/** A character of the log as a refusal names it: quoted as JSON writes it, with a C1 control, which JSON leaves as it is, as {@link printedText} writes it. */
const shownCharacter = (c) => printedText(JSON.stringify(c));
/** Why the log can't be read where `scan` stopped, in words. */
function formProblem(text, scan) {
    switch (scan.problem) {
        case "unbalanced": return `an unbalanced ) at offset ${scan.at}`;
        case "string-char": return `the string that starts at offset ${scan.at} holds ${shownCharacter(text[scan.bad])} at offset ${scan.bad}, a character Verus writes escaped`;
        case "string-end": return `a string that starts at offset ${scan.at} never ends`;
        case "atom-char": return `${shownCharacter(text[scan.bad])} at offset ${scan.at} is a character Verus never writes outside a string`;
        default: return "a form is never closed";
    }
}
/**
 * Each top-level form of the S-expressions in `text`, a `(…)` list of atoms, quoted strings (unescaped) and lists, handed
 * to `onForm` as soon as it closes and kept nowhere else, so the log of a large crate is never held as one tree: the
 * shared crate of a large workspace can write a 152 MB log, whose whole tree a CI runner's Node heap doesn't hold.
 * readVirForm decides where each form ends and what its tokens are, and refuses a log the pinned Verus never writes:
 * an unbalanced or unterminated form, a string holding a character Verus writes escaped or an escape it never writes,
 * or an atom that is empty or holds a control character.
 */
function eachVirForm(text, onForm) {
    let index = 0;
    while (index < text.length) {
        const scan = readVirForm(text, index);
        if (scan.problem !== "") {
            // Each string read lies before where reading stopped, so a bad escape in one is named before the problem there.
            for (const [k, kind] of scan.kinds.entries()) {
                if (kind === "str" && stringValue(text, scan.starts[k], scan.ends[k]) === undefined)
                    throw escapeProblem(text, scan.starts[k], scan.ends[k]);
            }
            throw new VirLogError(formProblem(text, scan));
        }
        if (!scan.kinds.length)
            return;
        onForm(formNode(text, scan));
        index = scan.next;
    }
}
/**
 * The node of the form `scan` read whole: built from its last token back, each token taken off `scan`'s lists as it is
 * read, so a large form's tokens and its nodes are never both held whole. Fails on the form's first string, from its
 * start, with an escape Verus never writes.
 */
function formNode(text, scan) {
    const { kinds, starts, ends } = scan;
    scan.depths.length = 0;
    const stack = [[]];
    let refused;
    for (let kind = kinds.pop(); kind !== undefined; kind = kinds.pop()) {
        const start = starts.pop();
        const end = ends.pop();
        if (kind === ")")
            stack.push([]);
        else if (kind === "(") {
            const items = stack.pop().reverse();
            stack.at(-1).push({ t: "list", i: items });
        }
        else if (kind === "atom")
            stack.at(-1).push({ t: "atom", s: text.slice(start, end) });
        else {
            const value = stringValue(text, start, end);
            if (value === undefined)
                refused = escapeProblem(text, start, end);
            stack.at(-1).push({ t: "str", s: value ?? "" });
        }
    }
    if (refused)
        throw refused;
    return stack[0][0];
}
/** The S-expressions in `text`: each top-level form, a `(…)` list of atoms, quoted strings (unescaped) and lists. */
function parseVir(text) {
    const forms = [];
    eachVirForm(text, form => forms.push(form));
    return forms;
}
const isList = (node) => node?.t === "list";
const isAtom = (node, text) => node?.t === "atom" && (text === undefined || node.s === text);
/** A list's `:key value` pairs, from the second element on: `(Function :name (Fun …) :mode Exec …)`. */
function fieldsOf(list) {
    const fields = new Map();
    for (let index = 1; index < list.i.length; index++) {
        const key = list.i[index];
        if (isAtom(key) && key.s.startsWith(":") && index + 1 < list.i.length)
            fields.set(key.s.slice(1), list.i[++index]);
    }
    return fields;
}
/** The text of an atom, or undefined when the node is anything else. */
const atomText = (node) => node?.t === "atom" ? node.s : undefined;
/** Where a span string, `src/../spec/increment.rs:6:1: 6:36 (#0)`, points: its file as rustc was given it, and its first line. */
function parseSpan(span) {
    const found = /^(.*):(\d+):(\d+): (\d+):(\d+) \(#(\d+)\)$/.exec(span);
    return found ? { file: found[1], line: Number(found[2]), column: Number(found[3]), macro: found[6] !== "0" } : { file: span, line: 1, column: 1, macro: false };
}
/**
 * A path as the log prints it (`vir::printer::path_to_node`): the crate, then `::` and each segment, so that the root
 * module of a crate with no segment is `increment::`. A name is a Rust identifier, or one Verus makes for an item of its
 * own, which may hold `%` but never starts with one of the marks above (`clone_clause_autoderived%`, `default%…`); a
 * segment that starts with a mark and isn't that mark's shape fails, so a path is never misread.
 */
function readVirPath(text) {
    const parts = readVirPathParts(text);
    if (!parts.crate)
        throw new VirLogError(`a path that names no crate: ${text}`);
    const segments = parts.segments.map((segment) => {
        const read = readVirSegment(segment);
        if (read.kind === "bad")
            throw new VirLogError(`a path segment the pinned Verus never writes, ${JSON.stringify(segment)}, in ${text}`);
        if (read.kind === "unnamed")
            return { namespace: undefined, text: read.name, foreign: read.foreign };
        return { namespace: read.type ? "type" : "value", name: read.name, disambiguator: read.digits === "" ? 0 : Number(read.digits) };
    });
    return { krate: parts.krate, segments };
}
/** `text`, a name read from Rust code (the crate's source, a build's expansion, rustc's own source or output), as a {@link RustName}; never a path of the log. */
const rustName = (text) => text;
/** The last segment of a Rust name, `Clone` for `core::clone::Clone`. */
const lastRustSegment = (name) => name.split("::").at(-1);
/** The path of the item `path` is in: the impl `app::impl&%0` of its method `app::impl&%0::get`. */
const parentPath = (path) => path.slice(0, path.lastIndexOf("::"));
/**
 * The Rust name of a path of the log, as Verus's `path_as_friendly_rust_name` writes it and as Rust code names the item:
 * each name without its namespace or disambiguator, and a foreign block's segment left out, since Rust declares a
 * foreign item in the module around the block, so `increment::t%io::read_input` is `increment::io::read_input`. Two
 * paths Verus keeps apart (a `const _` and another, `mod m` and `fn m`) can have one Rust name, so a path of the log
 * keeps Verus's text as its identity, and this is the one way any of them meets a name read from Rust code, written by
 * a person, or printed.
 */
function friendlyName(path) {
    const { krate, segments } = readVirPath(path);
    return [krate, ...segments.flatMap(segment => segment.namespace === undefined ? segment.foreign ? [] : [segment.text] : [segment.name])].join("::");
}
/** The text a node prints as, with each form on one line: how a path or a name reads in a message. */
function printNode(node) {
    if (node.t === "atom")
        return node.s;
    if (node.t === "str")
        return `"${node.s}"`;
    return `(${node.i.map(printNode).join(" ")})`;
}
/** A node as a refusal shows it: printNode's text as {@link printedText} writes it. An atom holds no control, so each is in a string, from an escape (`\n`, `\u{9b}`) the reader read. */
const shownNode = (node) => printedText(printNode(node));
const requiredFields = ["name", "owning_module", "mode", "item_kind", "attrs", "proxy", "require", "ensure"];
/** The atom `node` is, as a path of the log, or undefined for any other node. */
const pathText = (node) => atomText(node);
/** The path in `(Fun :path x)` or `(Dt Path x)`, or undefined. */
function pathOf(node) {
    if (!isList(node))
        return undefined;
    const [head, second, third] = node.i;
    if (isAtom(head, "Fun") && isAtom(second, ":path"))
        return pathText(third);
    if (isAtom(head, "Dt") && isAtom(second, "Path"))
        return pathText(third);
    return undefined;
}
/** Each place in `node`, with the span of the nearest form around it that has one, where `visit` finds something. */
function walk(node, span, visit, parent) {
    if (!isList(node))
        return;
    const own = (isAtom(node.i[0], "@") || isAtom(node.i[0], "@@")) && node.i[1]?.t === "str" ? node.i[1].s : span;
    visit(node, parent, own);
    for (const child of node.i)
        walk(child, own, visit, node);
}
function spanAt(span, fallback) {
    if (span === undefined)
        return fallback;
    const { file, line } = parseSpan(span);
    return { file, line };
}
/** The function in a `(@ "span" (Function …))` form. */
function functionOf(form, spanText) {
    const body = form.i[2];
    if (!isList(body))
        throw new VirLogError("a Function form holds no fields");
    const fields = fieldsOf(body);
    for (const name of requiredFields)
        if (!fields.has(name))
            throw new VirLogError(`a Function form has no :${name}`);
    const path = pathOf(fields.get("name"));
    if (path === undefined)
        throw new VirLogError(`a Function form's :name isn't a (Fun :path …): ${shownNode(fields.get("name"))}`);
    const attrs = fields.get("attrs");
    if (!isList(attrs) || !isAtom(attrs.i[0], "FunctionAttrs"))
        throw new VirLogError(`the function ${path} has no FunctionAttrs`);
    const attributes = new Map([...fieldsOf(attrs)].map(([key, value]) => [key, printNode(value)]));
    const proxy = fields.get("proxy");
    const declared = parseSpan(spanText);
    const assumptions = [];
    const resolutions = [];
    const undeclaredCalls = [];
    walk(body, spanText, (list, parent, span) => {
        const head = list.i.findIndex(item => isAtom(item, "AssertAssume"));
        if (head !== -1 && list.i.some((item, at) => isAtom(item, ":is_assume") && isAtom(list.i[at + 1], "true")))
            (inferredResolution(list, span) ? resolutions : assumptions).push(spanAt(span, declared));
        if (isAtom(list.i[0], "CallTargetAttrs") && fieldsOf(list).get("assume_external_allowed") && isAtom(fieldsOf(list).get("assume_external_allowed"), "true")) {
            const callee = parent?.i.map(pathOf).find(entry => entry !== undefined);
            undeclaredCalls.push({ callee, ...spanAt(span, declared) });
        }
    });
    return {
        path, span: { file: declared.file, line: declared.line, column: declared.column }, owningModule: pathText(fields.get("owning_module")) ?? "", mode: atomText(fields.get("mode")) ?? "", itemKind: printNode(fields.get("item_kind")),
        proxy: proxy !== undefined && !isAtom(proxy, "None") ? printNode(proxy) : undefined, attributes, assumptions, resolutions, undeclaredCalls, kind: fields.get("kind"),
    };
}
/** The span and the `(> …)` form of an expression, `(@@ "span" (> …) type)`, or undefined for any other node. */
function spannedExpression(node) {
    if (!isList(node) || !isAtom(node.i[0], "@@") || node.i[1]?.t !== "str" || !isList(node.i[2]) || !isAtom(node.i[2].i[0], ">"))
        return undefined;
    return { span: node.i[1].s, form: node.i[2] };
}
/**
 * Whether the `(> AssertAssume …)` form `assume`, at `span`, is one Verus's resolution inference wrote
 * (`resolution_inference::make_assume`), not the crate: `assume(has_resolved(p))` of a place `p` that goes out of use,
 * under the `IsVariant` conditions its enum fields need, with the assume, `has_resolved` and the read of `p` all at
 * the place's own span and the read a spec read with no id (`place_to_spec_expr`'s `u64::MAX`). A macro can write one
 * that looks the same (a proc macro's tokens all have its call's span), so the account has `--no-cheating` find any
 * written in the crate (see checkResolutions in account.ts).
 */
function inferredResolution(assume, span) {
    let expression = spannedExpression(fieldsOf(assume).get("expr"));
    while (expression !== undefined && isAtom(expression.form.i[1], "Logical") && isList(expression.form.i[2]) && printNode(expression.form.i[2]) === "(LogicalOp Implies)")
        expression = spannedExpression(expression.form.i[4]);
    if (expression === undefined || expression.span !== span || !isAtom(expression.form.i[1], "UnaryOpr") || !isList(expression.form.i[2]) || !isAtom(expression.form.i[2].i[1], "HasResolved"))
        return false;
    const read = spannedExpression(expression.form.i[3]);
    const kind = read === undefined ? undefined : read.form.i[3];
    return read !== undefined && read.span === span && isAtom(read.form.i[1], "ReadPlace") && isList(kind) && printNode(kind) === "(UnfinalizedReadKind :preliminary_kind (ReadKind Spec) :id 18446744073709551615)";
}
/**
 * Each atom of `node` that is a path the reader names items by, wherever it is: in `(Fun :path x)` and `(Dt Path x)`,
 * and after `:owning_module`, `:def_path` (an `impl Trait`'s type, `(Typ Opaque :def_path app::f::opaque%0 …)`),
 * `:trait_path` and `:impl_path`.
 */
function pathAtoms(node, found) {
    if (!isList(node))
        return;
    const [head, second, third] = node.i;
    if (((isAtom(head, "Fun") && isAtom(second, ":path")) || (isAtom(head, "Dt") && isAtom(second, "Path"))) && isAtom(third))
        found.add(third.s);
    for (let at = 0; at < node.i.length; at++) {
        const item = node.i[at];
        if ([":owning_module", ":def_path", ":trait_path", ":impl_path"].some(key => isAtom(node.i[at - 1], key)) && isAtom(item) && item.s !== "None")
            found.add(item.s);
        pathAtoms(item, found);
    }
}
/** Fails, naming it, on a path of `forms` the reader names items by that isn't written as the pinned Verus writes one ({@link readVirPath}). */
function checkPaths(form) {
    const found = new Set();
    if (isList(form) && ["trait", "trait_impl", "external_type", "module_id", "group_id"].some(head => isAtom(form.i[0], head)))
        for (const item of form.i.slice(1))
            if (isAtom(item))
                found.add(item.s);
    pathAtoms(form, found);
    for (const path of found)
        readVirPath(path);
}
/**
 * The functions, datatypes and external items of the VIR log `text`, each by its path as Verus printed it, which tells
 * apart every two items Verus keeps apart ({@link friendlyName} gives its Rust name). Fails with a `VirLogError`, naming
 * why, on a log this reader can't be sure it read whole: it is not balanced, a string or a path isn't written as the
 * pinned Verus writes one, a function or datatype lacks a field, or it doesn't end with the `arch_word_bits` item Verus
 * writes last.
 */
function readVirLog(text) {
    const log = { functions: [], datatypes: [], externalFns: [], externalTypes: [], traitImpls: new Map(), traits: new Set() };
    let last = undefined;
    eachVirForm(text, form => {
        last = form;
        if (!isList(form))
            throw new VirLogError("a top-level form of the log isn't a list");
        checkPaths(form);
        const [head, second, third] = form.i;
        if (isAtom(head, "@") && second?.t === "str" && isList(third) && ["Function", "Datatype", "AssocTypeImpl"].some(kind => isAtom(third.i[0], kind))) {
            if (isAtom(third.i[0], "Function"))
                log.functions.push(functionOf(form, second.s));
            else if (isAtom(third.i[0], "Datatype")) {
                const fields = fieldsOf(third);
                const path = pathOf(fields.get("name"));
                const transparency = fields.get("transparency");
                if (path === undefined || transparency === undefined)
                    throw new VirLogError("a Datatype form has no :name or :transparency");
                const proxy = fields.get("proxy");
                const declared = parseSpan(second.s);
                log.datatypes.push({
                    path, span: { file: declared.file, line: declared.line }, owningModule: pathText(fields.get("owning_module")) ?? "",
                    transparent: isList(transparency) && transparency.i.some(item => isAtom(item, "WhenVisible")), proxy: proxy !== undefined && !isAtom(proxy, "None"),
                    destructor: isAtom(fields.get("destructor"), "true"),
                });
            }
        }
        else if (isAtom(head, "external_fn")) {
            const path = pathOf(second);
            if (path === undefined)
                throw new VirLogError("an external_fn form names no function");
            log.externalFns.push(path);
        }
        else if (isAtom(head, "external_type")) {
            const path = pathText(second);
            if (path === undefined)
                throw new VirLogError("an external_type form names no type");
            log.externalTypes.push(path);
        }
        else if (isAtom(head, "trait")) {
            const path = form.i.length === 2 ? pathText(second) : undefined;
            if (path === undefined)
                throw new VirLogError("a trait form isn't (trait <path>)");
            log.traits.add(path);
        }
        else if (isAtom(head, "trait_impl")) {
            const [impl, trait] = [pathText(second), pathText(third)];
            if (impl === undefined || trait === undefined)
                throw new VirLogError("a trait_impl form names no impl or no trait");
            log.traitImpls.set(impl, trait);
        }
        else if (!["group_id", "module_id", "arch_word_bits"].some(kind => isAtom(head, kind))) {
            // `vir::printer::write_krate` writes these forms and no other; a damaged or unknown one isn't skipped.
            throw new VirLogError(`a top-level form of the log isn't one the pinned Verus writes: ${shownNode(form).slice(0, 200)}`);
        }
    });
    if (!isList(last) || !isAtom(last.i[0], "arch_word_bits"))
        throw new VirLogError("the log doesn't end with the arch_word_bits item Verus writes last, so it may be partial");
    return log;
}
/**
 * The trait impls of `crate.impl_names`, the file `--log impl-names` writes, by their path in `log`, the VIR log of the
 * same run: one line per impl, `<impl>   ###   <trait>   ###   <the trait's type arguments, Self first>   ###   <span>`.
 * Verus writes both from one list of the crate's trait impls, so the lines are in the order of the log's `trait_impl`
 * forms; and it names each impl and trait there by its {@link friendlyName}, which leaves out the disambiguator that
 * tells two impls in two `const _` blocks apart. So each line is the log's impl at its own place in that order, and must
 * name it and its trait. A line of another shape, or a file that doesn't list the log's impls so, fails, so a format this
 * reader doesn't know is never read as no impls, and no impl takes another's place.
 */
function readImplNames(text, log) {
    const impls = new Map();
    const lines = text.split("\n").filter(line => line.trim());
    const paths = [...log.traitImpls];
    if (lines.length !== paths.length)
        throw new VirLogError(`the impl names list ${lines.length} impl(s), and the VIR log ${paths.length}`);
    for (const [index, line] of lines.entries()) {
        const parts = line.split("   ###   ");
        if (parts.length !== 4)
            throw new VirLogError(`a line of the impl names isn't <impl> ### <trait> ### <types> ### <span>: ${printedText(line.slice(0, 200))}`);
        const [impl, trait, types, span] = parts;
        const [path, traitPath] = paths[index];
        if (impl.trim() !== friendlyName(path) || trait.trim() !== friendlyName(traitPath))
            throw new VirLogError(`line ${index + 1} of the impl names is ${printedText(impl.trim())} of ${printedText(trait.trim())}, and the VIR log's impl there is ${path} of ${traitPath}`);
        // Verus writes the types from Rust names, primitives and numbers (typ_to_diagnostic_str), never with a control
        // character, and the account prints the impl's type as it is. The span's file is a path, which is printed through printedPath.
        const control = /[\u0000-\u001f\u0080-\u009f]/.exec(types.trim());
        if (control)
            throw new VirLogError(`line ${index + 1} of the impl names names a type with ${shownCharacter(control[0])}, a character Verus never writes in one: ${printedText(types.trim().slice(0, 200))}`);
        let depth = 0;
        let end = types.length;
        for (let at = 0; at < types.length; at++) {
            if ("<([".includes(types[at]))
                depth++;
            else if (">)]".includes(types[at]))
                depth--;
            else if (types[at] === "," && depth === 0) {
                end = at;
                break;
            }
        }
        const where = parseSpan(span.trim());
        impls.set(path, { trait: rustName(trait.trim()), self: rustName(types.slice(0, end).trim()), file: where.file, line: where.line, macro: where.macro });
    }
    return impls;
}
/**
 * The traits of `log` whose every method, as the log has them, is a spec or proof function, by their paths as the log
 * prints them.
 */
function ghostTraits(log) {
    return new Set([...log.traits].filter(trait => {
        const methods = log.functions.filter(fn => fn.path.startsWith(`${trait}::`) && !fn.path.slice(trait.length + 2).includes("::"));
        return methods.length > 0 && methods.every(fn => fn.mode === "Spec" || fn.mode === "Proof");
    }));
}
/**
 * The Rust names of the traits of `log` whose every method, as the log has them, is a spec or proof function: a plain
 * build keeps each as a trait with no method, in the type namespace of its path.
 */
function ghostTraitPaths(log) {
    return new Set([...ghostTraits(log)].map(friendlyName));
}
/**
 * The Rust names of the ghost items of `log` that a verifier-only `use` may import, by their full paths: every spec or
 * proof function (spec consts among them), and every trait whose methods, as the log has them, are all spec or proof
 * functions, at a path where the log holds nothing else. A `use` brings in every item at its path, in the type, value and
 * macro namespaces alike, so a path that also holds an exec function, a type, a trait with a method that runs, or a
 * function or type Verus ignores isn't ghost: importing it for the verifier alone would bring that in too. Verus prints a
 * name in the type namespace apart from one in the value namespace (`t%Get` and `Get`), and a `use` names both, so the
 * paths are compared by their Rust names.
 */
function ghostPaths(log) {
    const traits = ghostTraits(log);
    const ghost = new Set([...log.functions.filter(fn => fn.mode === "Spec" || fn.mode === "Proof").map(fn => fn.path), ...traits].map(friendlyName));
    const runs = [
        ...log.functions.filter(fn => fn.mode !== "Spec" && fn.mode !== "Proof").map(fn => fn.path),
        ...log.datatypes.map(datatype => datatype.path),
        ...[...log.traits].filter(trait => !traits.has(trait)),
        ...log.externalFns,
        ...log.externalTypes,
    ];
    for (const path of runs)
        ghost.delete(friendlyName(path));
    return ghost;
}
return { VirLogError, eachVirForm, parseVir, fieldsOf, atomText, parseSpan, readVirPath, rustName, lastRustSegment, parentPath, friendlyName, printNode, pathText, readVirLog, readImplNames, ghostTraitPaths, ghostPaths };
})();

// trust-list-rules.ts
const module_backends_verus_trust_list_rules = (() => {
/**
 * The rules the Verus trust list check decides by, on plain values: which items of Verus's log the account reports,
 * which attributes are trust, the key each reported piece and each line of a trust list is matched by, and the order the
 * pieces take lines in. trust.ts reads the log and prints the lines; this file only decides, so LemmaScript proves it.
 */
/** The crate a path of Verus's log is in: its text before the first `::`, or the whole path when it has none. */
function crateOf(path) {
    // Note: the rule itself, so a proof that imports this file can apply it.
    //@ ensures \result === (path.indexOf("::") < 0 ? path : path.slice(0, path.indexOf("::")))
    const cut = path.indexOf("::");
    return cut < 0 ? path : path.slice(0, cut);
}
/** Whether a path is vstd's, which Verus's own `--no-cheating` exempts and the pinned release provides. */
function isVstdPath(path) {
    // Note: the rule itself, so a proof that imports this file can apply it.
    //@ ensures \result <==> (path === "vstd" || path.slice(0, 6) === "vstd::")
    return path === "vstd" || path.slice(0, 6) === "vstd::";
}
/** Whether `name` is a crate of the standard library's or vstd's, whose own items the log holds and nothing here reports. */
function isToolchainCrate(name) {
    // Note: the rule itself, so a proof that imports this file can apply it.
    //@ ensures \result <==> (name === "std" || name === "core" || name === "alloc" || name === "vstd" || name === "verus_builtin" || name === "verus_builtin_macros" || name === "verus_state_machines_macros")
    return name === "std" || name === "core" || name === "alloc" || name === "vstd" || name === "verus_builtin" || name === "verus_builtin_macros" || name === "verus_state_machines_macros";
}
/**
 * Whether a function of the log is audited, from the module that owns it (`owner`): not vstd's, and in the audited crate when the
 * account names one (`named`, with its name in `crate`).
 */
function functionAudited(owner, crate, named) {
    // The trust account audits a function only when vstd doesn't own it and, when the account names a crate, the function's own crate is that one
    //@ ensures \result <==> (!(owner === "vstd" || owner.slice(0, 6) === "vstd::") && (!named || crateOf(owner) === crate))
    return !isVstdPath(owner) && (!named || crateOf(owner) === crate);
}
/** Whether a datatype of the log is audited, from the module that owns it (`owner`): not vstd's or the toolchain's, and in the audited crate when the account names one. */
function datatypeAudited(owner, crate, named) {
    // The trust account audits a type only when neither vstd nor the standard library owns it and, when the account names a crate, the type's own crate is that one
    //@ ensures \result <==> (!(owner === "vstd" || owner.slice(0, 6) === "vstd::") && !isToolchainCrate(crateOf(owner)) && (!named || crateOf(owner) === crate))
    return !isVstdPath(owner) && !isToolchainCrate(crateOf(owner)) && (!named || crateOf(owner) === crate);
}
/**
 * Whether a function or type the log lists as ignored by Verus is audited: not the toolchain's, not also declared to
 * Verus (`declared`: the log holds it as a function or a datatype too), and in the audited crate when the account names one.
 */
function externalAudited(path, declared, crate, named) {
    // The trust account audits code Verus ignores only when the standard library and vstd don't own it, Verus doesn't also declare it, and, when the account names a crate, it is in that crate
    //@ ensures \result <==> (!isToolchainCrate(crateOf(path)) && !declared && (!named || crateOf(path) === crate))
    return !isToolchainCrate(crateOf(path)) && !declared && (!named || crateOf(path) === crate);
}
/** The id of the trust item a `FunctionAttrs` flag adds when Verus prints it true, or "" when the flag isn't trust. */
function trustFlagId(flag) {
    // Note: the table itself, so a proof that imports this file can apply it.
    //@ ensures \result === (flag === "is_external_body" ? "external_body" : flag === "exec_assume_termination" ? "assume_termination" : flag === "exec_allows_no_decreases_clause" ? "exec_allows_no_decreases_clause" : flag === "integer_ring" ? "integer_ring" : flag === "assume_compatibility_with_trait_spec" ? "assume_compatibility_with_trait_spec" : "")
    if (flag === "is_external_body")
        return "external_body";
    if (flag === "exec_assume_termination")
        return "assume_termination";
    if (flag === "exec_allows_no_decreases_clause")
        return "exec_allows_no_decreases_clause";
    if (flag === "integer_ring")
        return "integer_ring";
    if (flag === "assume_compatibility_with_trait_spec")
        return "assume_compatibility_with_trait_spec";
    return "";
}
/** Whether the trust item a `FunctionAttrs` flag adds is an unproved assumption, which is never a trusted piece: only `assume_termination`'s is. */
function trustFlagAssumes(flag) {
    // Note: the table itself, so a proof that imports this file can apply it.
    //@ ensures \result <==> flag === "exec_assume_termination"
    return flag === "exec_assume_termination";
}
/**
 * Whether a `FunctionAttrs` flag is proof strategy or Verus's modelling of the function, never trust; and
 * `no_cheating_trusted`, which `#[verus::trusted]` sets to let `--no-cheating` accept the function's assumptions, each of
 * which the account lists on its own.
 */
function isBenignAttribute(flag) {
    // Note: the table itself, so a proof that imports this file can apply it.
    //@ ensures \result <==> (flag === "inline" || flag === "broadcast_forall" || flag === "broadcast_forall_only" || flag === "no_auto_trigger" || flag === "bit_vector" || flag === "atomic" || flag === "is_decrease_by" || flag === "check_recommends" || flag === "nonlinear" || flag === "spinoff_prover" || flag === "memoize" || flag === "print_zero_args" || flag === "print_as_method" || flag === "prophecy_dependent" || flag === "size_of_broadcast_proof" || flag === "is_type_invariant_fn" || flag === "is_unsafe" || flag === "impls_cannot_extend_spec" || flag === "is_async" || flag === "is_drop" || flag === "has_trivial_clone" || flag === "no_cheating_trusted")
    return flag === "inline" || flag === "broadcast_forall" || flag === "broadcast_forall_only" || flag === "no_auto_trigger" || flag === "bit_vector" || flag === "atomic" || flag === "is_decrease_by" || flag === "check_recommends" || flag === "nonlinear" || flag === "spinoff_prover" || flag === "memoize" || flag === "print_zero_args" || flag === "print_as_method" || flag === "prophecy_dependent" || flag === "size_of_broadcast_proof" || flag === "is_type_invariant_fn" || flag === "is_unsafe" || flag === "impls_cannot_extend_spec" || flag === "is_async" || flag === "is_drop" || flag === "has_trivial_clone" || flag === "no_cheating_trusted";
}
/** Whether a `FunctionAttrs` field isn't a flag: a function or a set of places, a number, or none. */
function isStructuralAttribute(flag) {
    // Note: the table itself, so a proof that imports this file can apply it.
    //@ ensures \result <==> (flag === "auto_ext_equal" || flag === "autospec" || flag === "rlimit")
    return flag === "auto_ext_equal" || flag === "autospec" || flag === "rlimit";
}
/** Whether `c` is one character a regular expression's `\w` matches: an ASCII letter or digit, or `_`. */
function isWordChar(c) {
    // Note: the rule itself, so a proof that imports this file can apply it to a given character.
    //@ ensures \result <==> (c.length === 1 && (c >= "A" && c <= "Z" || c >= "a" && c <= "z" || c >= "0" && c <= "9" || c === "_"))
    return c.length === 1 && (c >= "A" && c <= "Z" || c >= "a" && c <= "z" || c >= "0" && c <= "9" || c === "_");
}
/**
 * Whether a function is a spec function with no body Verus may read (`uninterp spec fn`, or `external_body` on a spec
 * fn), from its `mode` and its `:item_kind` form as the log prints them: it states nothing, so it assumes nothing.
 */
function bodylessSpec(mode, itemKind) {
    // Note: the rule itself, so a proof that imports this file can apply it.
    //@ ensures \result <==> (mode === "Spec" && itemKind.slice(0, 18) === "(ItemKind Function" && (itemKind.length === 18 || !isWordChar(itemKind.slice(18, 19))))
    return mode === "Spec" && itemKind.slice(0, 18) === "(ItemKind Function" && (itemKind.length === 18 || !isWordChar(itemKind.slice(18, 19)));
}
/**
 * What a `FunctionAttrs` field `flag`, which Verus printed as `value`, adds to the account: its trust item's id,
 * `unknown-attribute` for one this audit can't judge, or "" for nothing. `bodyless` is {@link bodylessSpec} of the function.
 */
function attributeItem(flag, value, bodyless) {
    // The trust account adds an item for every attribute Verus prints true that isn't proof strategy, and for every value it doesn't know, so no attribute is passed over unread
    //@ ensures \result === "" <==> (value === "false" || (value === "true" ? isBenignAttribute(flag) || (flag === "is_external_body" && bodyless) : isStructuralAttribute(flag) || isBenignAttribute(flag) || trustFlagId(flag) !== ""))
    //@ ensures value === "true" && trustFlagId(flag) !== "" && !(flag === "is_external_body" && bodyless) ==> \result === trustFlagId(flag)
    //@ ensures \result !== "" && \result !== trustFlagId(flag) ==> \result === "unknown-attribute"
    if (value !== "true") {
        if (value === "false" || isStructuralAttribute(flag) || isBenignAttribute(flag) || trustFlagId(flag) !== "")
            return "";
        return "unknown-attribute";
    }
    if (flag === "is_external_body" && bodyless)
        return "";
    if (trustFlagId(flag) !== "")
        return trustFlagId(flag);
    if (isBenignAttribute(flag))
        return "";
    return "unknown-attribute";
}
/** The key a reported piece is matched by, its id and its Rust name with one space between; and, with its path in place of the name, the piece's identity. */
function itemKey(id, name) {
    // Note: the rule itself, so a proof that imports this file can apply it.
    //@ ensures \result === id + " " + name
    return id + " " + name;
}
/**
 * Whether `c` is one character a regular expression's `\s` matches, the white space and line ends JavaScript's trim
 * takes off too.
 */
function isListSpace(c) {
    // Note: no contract: the rule is this one expression, which a test compares with \s on every code unit.
    return c === "\t" || c === "\n" || c === "\u000b" || c === "\u000c" || c === "\r" || c === " " || c === "\u00a0" || c === "\u1680" || (c.length === 1 && c >= "\u2000" && c <= "\u200a") || c === "\u2028" || c === "\u2029" || c === "\u202f" || c === "\u205f" || c === "\u3000" || c === "\ufeff";
}
/** Whether `c` ends a comment: one of the line ends a regular expression's `.` doesn't match. */
function endsComment(c) {
    // Note: no contract: lsc reads no \u escape in a contract, and a test compares the rule with `.` on every code unit.
    return c === "\n" || c === "\r" || c === "\u2028" || c === "\u2029";
}
/**
 * The key `line` names, read from its character `i` on, when `inComment` says a comment is open, `commentDone` says one
 * has ended (a line has one comment: the first `#` to the next line end), `gap` says white space came since the last word
 * and `key` holds the words so far: the words left once the comment is taken off, joined by single spaces.
 */
//@ pure
function keyFrom(line, i, inComment, commentDone, gap, key) {
    //@ type i nat
    //@ decreases line.length - i
    if (i >= line.length)
        return key;
    const c = line.slice(i, i + 1);
    if (inComment) {
        if (endsComment(c))
            return keyFrom(line, i + 1, false, true, true, key);
        return keyFrom(line, i + 1, true, commentDone, gap, key);
    }
    if (c === "#" && !commentDone)
        return keyFrom(line, i + 1, true, commentDone, gap, key);
    if (isListSpace(c))
        return keyFrom(line, i + 1, false, commentDone, true, key);
    if (gap && key.length > 0)
        return keyFrom(line, i + 1, false, commentDone, false, key + " " + c);
    return keyFrom(line, i + 1, false, commentDone, false, key + c);
}
/** The key a line of a trust list names: its words, without its comment, joined by single spaces, or "" for a line that names nothing. */
function lineKey(line) {
    //@ type i nat
    // A trust list line names the words left once its comment is taken off, joined by single spaces, so spacing and comments never change which piece it names
    //@ ensures \result === keyFrom(line, 0, false, false, false, "")
    let key = "";
    let gap = false;
    let inComment = false;
    let commentDone = false;
    let i = 0;
    while (i < line.length) {
        //@ invariant i <= line.length
        //@ invariant keyFrom(line, i, inComment, commentDone, gap, key) === keyFrom(line, 0, false, false, false, "")
        //@ decreases line.length - i
        const c = line.slice(i, i + 1);
        if (inComment) {
            if (endsComment(c)) {
                inComment = false;
                commentDone = true;
                gap = true;
            }
        }
        else if (c === "#" && !commentDone) {
            inComment = true;
        }
        else if (isListSpace(c)) {
            gap = true;
        }
        else {
            key = gap && key.length > 0 ? key + " " + c : key + c;
            gap = false;
        }
        i = i + 1;
    }
    return key;
}
/**
 * The pieces of `items` in the order they take lines of the list: each trusted piece, then each piece of code Verus
 * ignores, in the account's order and each identity once. An assumption is never a piece.
 */
function piecesInOrder(items) {
    //@ type i nat
    //@ type j nat
    // Every reported piece other than an assumption is offered to the list once, and every trusted piece is offered before any code Verus ignores, so trusted pieces take lines first
    //@ ensures forall(a: nat, forall(b: nat, a < b && b < \result.length && \result[a].ignored ==> \result[b].ignored))
    //@ ensures forall(a: nat, forall(b: nat, a < b && b < \result.length ==> \result[a].identity !== \result[b].identity))
    //@ ensures forall(m: nat, m < items.length && !items[m].assumption ==> exists(p: nat, p < \result.length && \result[p].identity === items[m].id + " " + items[m].path))
    //@ ensures forall(m: nat, m < items.length && !items[m].assumption && !items[m].ignored ==> exists(p: nat, p < \result.length && \result[p].identity === items[m].id + " " + items[m].path && !\result[p].ignored))
    //@ ensures forall(p: nat, p < \result.length ==> exists(m: nat, m < items.length && !items[m].assumption && \result[p].identity === items[m].id + " " + items[m].path && \result[p].key === items[m].id + " " + items[m].name && \result[p].ignored === items[m].ignored))
    // Within the trusted pieces and within the code Verus ignores, each piece is offered in the order the account first reports it, and keyed by that first report
    //@ ensures forall(a: nat, forall(b: nat, a < b && b < \result.length && \result[a].ignored === \result[b].ignored ==> forall(n: nat, n < items.length && !items[n].assumption && items[n].id + " " + items[n].path === \result[b].identity && items[n].ignored === \result[b].ignored ==> exists(m: nat, m < n && !items[m].assumption && items[m].id + " " + items[m].path === \result[a].identity && items[m].ignored === \result[a].ignored))))
    //@ ensures forall(p: nat, p < \result.length ==> exists(m: nat, m < items.length && !items[m].assumption && items[m].id + " " + items[m].path === \result[p].identity && items[m].ignored === \result[p].ignored && \result[p].key === items[m].id + " " + items[m].name && forall(n: nat, n < m ==> !(!items[n].assumption && items[n].id + " " + items[n].path === \result[p].identity && items[n].ignored === \result[p].ignored))))
    const pieces = [];
    const seen = new Set();
    let i = 0;
    while (i < items.length) {
        //@ invariant i <= items.length
        //@ invariant forall(p: nat, p < pieces.length ==> !pieces[p].ignored)
        //@ invariant forall(a: nat, forall(b: nat, a < b && b < pieces.length ==> pieces[a].identity !== pieces[b].identity))
        //@ invariant forall(m: nat, m < i && !items[m].assumption && !items[m].ignored ==> exists(p: nat, p < pieces.length && pieces[p].identity === items[m].id + " " + items[m].path))
        //@ invariant forall(p: nat, p < pieces.length ==> exists(m: nat, m < i && !items[m].assumption && items[m].id + " " + items[m].path === pieces[p].identity && items[m].ignored === pieces[p].ignored && pieces[p].key === items[m].id + " " + items[m].name && forall(n: nat, n < m ==> !(!items[n].assumption && items[n].id + " " + items[n].path === pieces[p].identity && items[n].ignored === pieces[p].ignored))))
        //@ invariant forall(a: nat, forall(b: nat, a < b && b < pieces.length ==> forall(n: nat, n < items.length && !items[n].assumption && items[n].id + " " + items[n].path === pieces[b].identity && items[n].ignored === pieces[b].ignored ==> exists(m: nat, m < n && !items[m].assumption && items[m].id + " " + items[m].path === pieces[a].identity && items[m].ignored === pieces[a].ignored))))
        //@ invariant forall(x: string, seen.has(x) <==> exists(p: nat, p < pieces.length && pieces[p].identity === x))
        //@ decreases items.length - i
        const item = items[i];
        const identity = itemKey(item.id, item.path);
        if (!item.assumption && !item.ignored && !seen.has(identity)) {
            pieces.push({ key: itemKey(item.id, item.name), identity: identity, ignored: false });
            seen.add(identity);
        }
        i = i + 1;
    }
    let j = 0;
    while (j < items.length) {
        //@ invariant j <= items.length
        //@ invariant forall(a: nat, forall(b: nat, a < b && b < pieces.length && pieces[a].ignored ==> pieces[b].ignored))
        //@ invariant forall(a: nat, forall(b: nat, a < b && b < pieces.length ==> pieces[a].identity !== pieces[b].identity))
        //@ invariant forall(m: nat, m < items.length && !items[m].assumption && !items[m].ignored ==> exists(p: nat, p < pieces.length && pieces[p].identity === items[m].id + " " + items[m].path && !pieces[p].ignored))
        //@ invariant forall(m: nat, m < j && !items[m].assumption ==> exists(p: nat, p < pieces.length && pieces[p].identity === items[m].id + " " + items[m].path))
        //@ invariant forall(p: nat, p < pieces.length ==> exists(m: nat, m < items.length && (!pieces[p].ignored || m < j) && !items[m].assumption && items[m].id + " " + items[m].path === pieces[p].identity && items[m].ignored === pieces[p].ignored && pieces[p].key === items[m].id + " " + items[m].name && forall(n: nat, n < m ==> !(!items[n].assumption && items[n].id + " " + items[n].path === pieces[p].identity && items[n].ignored === pieces[p].ignored))))
        //@ invariant forall(a: nat, forall(b: nat, a < b && b < pieces.length && pieces[a].ignored === pieces[b].ignored ==> forall(n: nat, n < items.length && !items[n].assumption && items[n].id + " " + items[n].path === pieces[b].identity && items[n].ignored === pieces[b].ignored ==> exists(m: nat, m < n && !items[m].assumption && items[m].id + " " + items[m].path === pieces[a].identity && items[m].ignored === pieces[a].ignored))))
        //@ invariant forall(x: string, seen.has(x) <==> exists(p: nat, p < pieces.length && pieces[p].identity === x))
        //@ decreases items.length - j
        const later = items[j];
        const laterIdentity = itemKey(later.id, later.path);
        if (!later.assumption && later.ignored && !seen.has(laterIdentity)) {
            pieces.push({ key: itemKey(later.id, later.name), identity: laterIdentity, ignored: true });
            seen.add(laterIdentity);
        }
        j = j + 1;
    }
    return pieces;
}
// The spot functions: exact answers, each proved from the contracts above alone, and each run by trust-list-rules.test.ts.
// They sit here, beside the reader their contracts name: lsc 0.6.6 writes an imported function's contract into a test
// module with that reader unqualified and without its module, so a spot in trust-list-rules.test.ts can't build.
// pdd_spot: a line with one space between the id and the name names that piece.
//@ ensures \result === "external_body app::io::read_input"
function spotLinePlain() {
    return lineKey("external_body app::io::read_input");
}
// pdd_spot: spaces and tabs around and between the words don't change the piece a line names.
//@ ensures \result === "external_body app::io::read_input"
function spotLineSpacing() {
    return lineKey("  external_body \t  app::io::read_input  ");
}
// pdd_spot: a comment after the words is no part of the piece a line names.
//@ ensures \result === "external_body app::io::read_input"
function spotLineComment() {
    return lineKey("external_body app::io::read_input  # stated in the plan");
}
// pdd_spot: a carriage return at the end of a line, as a file with Windows line ends has, is no part of the piece.
//@ ensures \result === "external_body app::io::read_input"
function spotLineCarriageReturn() {
    return lineKey("external_body app::io::read_input\r");
}
// pdd_spot: a line that is only a comment names nothing.
//@ ensures \result === ""
function spotLineOnlyComment() {
    return lineKey("# the trusted pieces the plan states");
}
// pdd_spot: a line of only white space names nothing.
//@ ensures \result === ""
function spotLineBlank() {
    return lineKey(" \t ");
}
// pdd_spot: a comment ends at a carriage return, and a hash after it is part of the words.
//@ ensures \result === "x #z"
function spotCommentEndsAtCarriageReturn() {
    return lineKey("x # y\r#z");
}
// pdd_spot: an external_body flag Verus prints true adds its trusted piece.
//@ ensures \result === "external_body"
function spotExternalBody() {
    return attributeItem("is_external_body", "true", false);
}
// pdd_spot: assume_termination's flag adds an item that is an assumption.
//@ ensures \result === "assume_termination"
function spotAssumeTermination() {
    return attributeItem("exec_assume_termination", "true", false);
}
// pdd_spot: external_body on a spec function with no body Verus may read adds nothing.
//@ ensures \result === ""
function spotBodylessSpec() {
    return attributeItem("is_external_body", "true", bodylessSpec("Spec", "(ItemKind Function)"));
}
// pdd_spot: a flag this audit doesn't know, printed true, adds an unknown-attribute item.
//@ ensures \result === "unknown-attribute"
function spotUnknownFlag() {
    return attributeItem("is_new_kind_of_trust", "true", false);
}
// pdd_spot: a field this audit doesn't know, printed with a value other than true or false, adds an unknown-attribute item.
//@ ensures \result === "unknown-attribute"
function spotUnknownValue() {
    return attributeItem("new_field", "Some(3)", false);
}
// pdd_spot: a structural field printed true is one this audit can't judge.
//@ ensures \result === "unknown-attribute"
function spotStructuralTrue() {
    return attributeItem("rlimit", "true", false);
}
// pdd_spot: proof strategy printed true adds nothing.
//@ ensures \result === ""
function spotBenignTrue() {
    return attributeItem("bit_vector", "true", false);
}
// pdd_spot: any flag printed false adds nothing.
//@ ensures \result === ""
function spotFlagFalse() {
    return attributeItem("is_new_kind_of_trust", "false", false);
}
// pdd_spot: a structural field printed with a value other than true or false adds nothing.
//@ ensures \result === ""
function spotStructuralValue() {
    return attributeItem("rlimit", "Some(10)", false);
}
// pdd_spot: a spec function's kind is read by its whole word: a longer kind name isn't a function's.
//@ ensures \result === false
function spotKindWholeWord() {
    return bodylessSpec("Spec", "(ItemKind FunctionLike)");
}
// pdd_spot: a function vstd owns isn't audited.
//@ ensures \result === false
function spotVstdFunction() {
    return functionAudited("vstd::seq", "app", true);
}
// pdd_spot: a function of another crate isn't audited when the account names its crate.
//@ ensures \result === false
function spotOtherCrateFunction() {
    return functionAudited("dep::io", "app", true);
}
// pdd_spot: a function of the named crate is audited.
//@ ensures \result === true
function spotOwnFunction() {
    return functionAudited("app::io", "app", true);
}
// pdd_spot: every crate's function is audited when the account names no crate.
//@ ensures \result === true
function spotUnnamedCrate() {
    return functionAudited("dep::io", "", false);
}
// pdd_spot: a type the standard library owns isn't audited.
//@ ensures \result === false
function spotStdType() {
    return datatypeAudited("std::net", "app", true);
}
// pdd_spot: a type the named crate owns is audited.
//@ ensures \result === true
function spotOwnType() {
    return datatypeAudited("app::net", "app", true);
}
// pdd_spot: a type of another crate isn't audited when the account names its crate.
//@ ensures \result === false
function spotOtherCrateType() {
    return datatypeAudited("dep::net", "app", true);
}
// pdd_spot: every crate's type is audited when the account names no crate.
//@ ensures \result === true
function spotUnnamedCrateType() {
    return datatypeAudited("dep::net", "", false);
}
// pdd_spot: code Verus ignores that the log also declares isn't audited as ignored code.
//@ ensures \result === false
function spotDeclaredExternal() {
    return externalAudited("app::io::read", true, "app", true);
}
// pdd_spot: code of the named crate that Verus ignores is audited.
//@ ensures \result === true
function spotOwnExternal() {
    return externalAudited("app::io::read", false, "app", true);
}
// pdd_spot: code of the standard library that Verus ignores isn't audited, even when the account names no crate.
//@ ensures \result === false
function spotToolchainExternal() {
    return externalAudited("core::mem", false, "", false);
}
// pdd_spot: code of another crate that Verus ignores isn't audited when the account names its crate.
//@ ensures \result === false
function spotOtherCrateExternal() {
    return externalAudited("dep::io::read", false, "app", true);
}
// pdd_spot: code of every crate that Verus ignores is audited when the account names no crate.
//@ ensures \result === true
function spotUnnamedCrateExternal() {
    return externalAudited("dep::io::read", false, "", false);
}
// pdd_spot: a trusted piece comes before code Verus ignores, whatever order the account lists them in.
//@ ensures \result.length === 2 && !\result[0].ignored && \result[0].key === "external_body app::io::read_input" && \result[1].ignored
function spotTrustedFirst() {
    return piecesInOrder([
        { id: "external", name: "app::io::helper", path: "app::io::helper", assumption: false, ignored: true },
        { id: "external_body", name: "app::io::read_input", path: "app::io::read_input", assumption: false, ignored: false },
    ]);
}
// pdd_spot: an assumption is never a piece.
//@ ensures \result.length === 0
function spotAssumptionNoPiece() {
    return piecesInOrder([{ id: "assume", name: "app::io::read_input", path: "app::io::read_input", assumption: true, ignored: false }]);
}
// pdd_spot: an item the account lists twice is one piece.
//@ ensures \result.length === 1
function spotOnePiecePerIdentity() {
    return piecesInOrder([
        { id: "external_body", name: "app::io::read_input", path: "app::io::read_input", assumption: false, ignored: false },
        { id: "external_body", name: "app::io::read_input", path: "app::io::read_input", assumption: false, ignored: false },
    ]);
}
// pdd_spot: two trusted pieces Rust names alike take lines in the order the account reports them.
//@ ensures \result.length === 2 && \result[0].identity === "external_body app::m%0::read" && \result[1].identity === "external_body app::m%1::read"
function spotAccountOrder() {
    return piecesInOrder([
        { id: "external_body", name: "app::m::read", path: "app::m%0::read", assumption: false, ignored: false },
        { id: "external_body", name: "app::m::read", path: "app::m%1::read", assumption: false, ignored: false },
    ]);
}
// pdd_spot: a piece the account reports twice is keyed by its first report.
//@ ensures \result.length === 1 && \result[0].key === "external_body app::first"
function spotFirstReportKeys() {
    return piecesInOrder([
        { id: "external_body", name: "app::first", path: "app::f", assumption: false, ignored: false },
        { id: "external_body", name: "app::second", path: "app::f", assumption: false, ignored: false },
    ]);
}
return { crateOf, isVstdPath, isToolchainCrate, functionAudited, datatypeAudited, externalAudited, trustFlagId, trustFlagAssumes, isBenignAttribute, isStructuralAttribute, isWordChar, bodylessSpec, attributeItem, itemKey, isListSpace, endsComment, keyFrom, lineKey, piecesInOrder, spotLinePlain, spotLineSpacing, spotLineComment, spotLineCarriageReturn, spotLineOnlyComment, spotLineBlank, spotCommentEndsAtCarriageReturn, spotExternalBody, spotAssumeTermination, spotBodylessSpec, spotUnknownFlag, spotUnknownValue, spotStructuralTrue, spotBenignTrue, spotFlagFalse, spotStructuralValue, spotKindWholeWord, spotVstdFunction, spotOtherCrateFunction, spotOwnFunction, spotUnnamedCrate, spotStdType, spotOwnType, spotOtherCrateType, spotUnnamedCrateType, spotDeclaredExternal, spotOwnExternal, spotToolchainExternal, spotOtherCrateExternal, spotUnnamedCrateExternal, spotTrustedFirst, spotAssumptionNoPiece, spotOnePiecePerIdentity, spotAccountOrder, spotFirstReportKeys };
})();

// trust.ts
const module_backends_verus_trust = (() => {
const { attributeItem, bodylessSpec, crateOf, datatypeAudited, externalAudited, functionAudited, itemKey, lineKey, piecesInOrder, trustFlagAssumes } = module_backends_verus_trust_list_rules;
const { friendlyName, parentPath, printNode } = module_backends_verus_vir;
const { printedPath } = module_workflows_lib_printed_path;
/** What each trust item a `FunctionAttrs` flag adds means, by the item's id ({@link trustFlagId}). */
const trustDetails = {
    external_body: "the body is trusted, not verified",
    assume_termination: "#[verifier::assume_termination] assumes the function terminates, never a trusted piece",
    exec_allows_no_decreases_clause: "#[verifier::exec_allows_no_decreases_clause] lets the function not terminate, and --no-cheating doesn't reject it",
    integer_ring: "#[verifier::integer_ring] hands the goal to Singular, a solver nothing here pins",
    assume_compatibility_with_trait_spec: "#[verifier::assume_compatibility_with_trait_spec] takes the method as keeping its trait's specification, unchecked, and --no-cheating rejects it",
};
/**
 * What the VIR log of a crate shows Verus trusting or assuming, read from Verus's own log and nothing else: every
 * assumption the proofs rest on, wherever it is written, in the crate or in any crate the verified code links. That is
 * what `--no-cheating` rejects (`well_formed`'s checks: an `external_body` or `assume_specification` function, an
 * `assume` or `admit`, `assume_termination`, `assume_compatibility_with_trait_spec`, and a call made through
 * `assume_externals_available_without_declaration`)
 * and what it lets through (`exec_allows_no_decreases_clause`, an opaque or specified datatype, a method of a trait impl
 * Verus ignores), the project's own specs of standard-library types and functions among them. Items owned by vstd, which
 * Verus's `--no-cheating` exempts too, and the standard library's and vstd's external items are left out; code Verus
 * ignores that verified code can't reach is marked `ignored`. Each has the path Verus resolved it to, wherever and however
 * a macro wrote it.
 */
function trustItems(log, scope = {}) {
    const items = [];
    const functions = new Set(log.functions.map(entry => entry.path));
    const datatypes = new Set(log.datatypes.map(entry => entry.path));
    const crate = scope.crate ?? "";
    const scoped = scope.crate !== undefined;
    for (const fn of log.functions) {
        if (!functionAudited(fn.owningModule, crate, scoped))
            continue;
        const at = (id, assumption, detail, span = fn.span) => items.push({ id, path: fn.path, file: span.file, line: span.line, assumption, ignored: false, detail });
        const bodyless = bodylessSpec(fn.mode, fn.itemKind);
        for (const [flag, value] of fn.attributes) {
            const id = attributeItem(flag, value, bodyless);
            if (id === "unknown-attribute")
                at(id, false, value === "true" ? `Verus prints ${flag} = true, a flag this audit doesn't know, so it can't tell whether it trusts the function` : `Verus prints ${flag} = ${value}, which this audit doesn't know`);
            else if (id !== "")
                at(id, trustFlagAssumes(flag), trustDetails[id]);
        }
        if (fn.proxy !== undefined)
            at("assume_specification", false, "the contract of a library function, taken on trust");
        for (const assumption of fn.assumptions)
            at("assume", true, "an assume, an admit or an assume_ in the function, however a macro wrote it, is an unproven assumption, never a trusted piece", assumption);
        for (const call of fn.undeclaredCalls.filter(entry => entry.callee === undefined || !functions.has(entry.callee)))
            at("assume_externals_available_without_declaration", false, `calls ${call.callee === undefined ? "a function" : friendlyName(call.callee)}, which Verus has no declaration for, through assume_externals_available_without_declaration`, call);
    }
    // The types whose Drop impl Verus checks: each verified `drop`'s impl is for the type its trait arguments name.
    const verifiedDrops = new Set(log.functions.filter(fn => fn.attributes.get("is_drop") === "true").flatMap(fn => {
        const kind = fn.kind;
        return (kind === undefined ? undefined : /:trait_typ_args \(\(Typ Datatype \(Dt Path (\S+?)\)/.exec(printNode(kind))?.[1]) ?? [];
    }));
    for (const datatype of log.datatypes) {
        // Who wrote the spec decides, not the type it is about: vstd's specs of the standard library's types are the
        // toolchain's, and the project's own spec of one (an `external_type_specification` of `std::net::IpAddr`) is trust.
        if (!datatypeAudited(datatype.owningModule, crate, scoped))
            continue;
        if (!datatype.transparent)
            items.push({ id: "external_body", path: datatype.path, file: datatype.span.file, line: datatype.span.line, assumption: false, ignored: false, detail: "the type is opaque to Verus, an external_body, so what its functions say of it is trusted" });
        if (datatype.proxy)
            items.push({ id: "external_type_specification", path: datatype.path, file: datatype.span.file, line: datatype.span.line, assumption: false, ignored: false, detail: "an external_type_specification declares a library type on trust" });
        // A type of the crate Verus knows, which verified code can hold, with a Drop impl Verus doesn't check: its drop
        // runs wherever verified code lets such a value go. A spec of one of the crate's own types doesn't cover its drop,
        // which the crate writes too; another crate's type's drop is its spec's trust.
        if (datatype.destructor && !verifiedDrops.has(datatype.path) && (!datatype.proxy || scoped && crateOf(datatype.path) === crate))
            items.push({ id: "drop", path: datatype.path, file: datatype.span.file, line: datatype.span.line, assumption: false, ignored: false, trait: "core::t%ops::t%drop::t%Drop", detail: "the Drop impl of a type verified code can hold, which Verus ignores: it runs wherever verified code lets such a value go, unchecked" });
    }
    for (const path of log.externalFns) {
        if (!externalAudited(path, functions.has(path), crate, scoped))
            continue;
        const owner = parentPath(path);
        const trait = log.traitImpls.get(owner);
        const named = scope.implNames?.get(owner);
        // Verus's log lists the impls of each trait it knows (declared in verus!, or given a spec by vstd or the project),
        // and an impl of one that Verus ignores is always trust: verified code can reach it in ways no call graph shows (an
        // `.await`, a generic function's trait bound). An impl of a trait Verus doesn't know isn't listed, and verified code
        // can't call it by name, as the pinned Verus refuses.
        if (trait !== undefined)
            items.push({ id: "external", path, file: named?.file ?? "", line: named?.line ?? 1, assumption: false, ignored: false, trait, ...named === undefined ? {} : { macro: named.macro, implFor: named.self }, detail: `a method of an impl of ${friendlyName(trait)}${named === undefined ? "" : ` for ${named.self}`} that Verus ignores, derived or written by hand: verified code reaching it relies on the trait's contract, which nothing checks for it` });
        else
            items.push({ id: "external", path, file: "", line: 1, assumption: false, ignored: true, detail: /::impl&%\d+::drop$/.test(path) ? "the drop of a Drop impl Verus ignores; when the type is one verified code can hold, its own `drop` item needs the TRUSTED comment" : "Verus ignores the function, which is declared outside verus! or marked external, and verified code can't call it without a contract" });
    }
    for (const path of log.externalTypes) {
        if (!externalAudited(path, datatypes.has(path), crate, scoped))
            continue;
        items.push({ id: "external", path, file: "", line: 1, assumption: false, ignored: true, detail: "Verus ignores the type, which is declared outside verus! or marked external" });
    }
    return items;
}
/** One line per item, for a reader: its kind, its full path as Rust names it, where it is, and what Verus does with it. */
const describeTrustItems = (items) => items.map(item => `${item.assumption ? "ASSUMPTION" : item.ignored ? "ignored   " : "trusted   "} ${item.id}  ${friendlyName(item.path)}  ${item.file ? `${printedPath(item.file)}:${item.line}` : "(no source location)"}  ${item.detail}`);
/**
 * Verus's account of what it trusts, compared with a trust list, as the earlier layout keeps one beside its crate: one
 * `<id> <path>` per line, such as `external_body app::io::read_input`, blank lines and `#` comments ignored, each path
 * as Rust names it. Each line is one piece: two items Verus keeps apart that Rust names alike (in `mod m` and in `fn m`)
 * need a line each. Every item Verus trusts that the list doesn't name, and every listed piece Verus doesn't trust, is
 * printed; an assumption (`assume`, `admit`, `assume_termination`) is never a trusted piece, so it differs even when
 * listed, and code Verus ignores that verified code can't reach needs no line. Gives back the comparison's heading and
 * each difference, none when both agree; the account refuses on each.
 */
function compareTrust(items, expected, file) {
    const listed = new Map();
    for (const line of expected.split("\n")) {
        const key = lineKey(line);
        if (key)
            listed.set(key, (listed.get(key) ?? 0) + 1);
    }
    const left = new Map(listed);
    const pieces = new Map();
    for (const item of items) {
        if (item.assumption || item.ignored)
            continue;
        const key = itemKey(item.id, friendlyName(item.path));
        pieces.set(key, (pieces.get(key) ?? new Set()).add(item.path));
    }
    // Each piece takes a line that names it, in the order piecesInOrder gives: the trusted ones, then code Verus ignores.
    const taken = new Map();
    for (const piece of piecesInOrder(items.map(item => ({ id: item.id, name: friendlyName(item.path), path: item.path, assumption: item.assumption, ignored: item.ignored })))) {
        const count = left.get(piece.key) ?? 0;
        if (count)
            left.set(piece.key, count - 1);
        taken.set(piece.identity, count > 0);
    }
    const lines = [];
    for (const item of items) {
        const key = itemKey(item.id, friendlyName(item.path));
        const where = item.file ? `${printedPath(item.file)}:${item.line}` : "(no source location)";
        if (item.assumption)
            lines.push(`NOT LISTED ${key}  ${printedPath(item.file)}:${item.line}  an assumption is never a trusted piece`);
        else if (!item.ignored && !taken.get(itemKey(item.id, item.path)))
            lines.push(`NOT LISTED ${key}  ${where}${listed.has(key) ? `  (the list names it ${listed.get(key)} time(s), and Verus keeps ${pieces.get(key).size} item(s) of this name apart: name it once for each)` : ""}`);
    }
    for (const [key, count] of left)
        if (count > 0)
            lines.push(`LISTED BUT NOT FOUND ${key}  (the list names it${listed.get(key) > count ? ` ${listed.get(key)} time(s), more than the ${listed.get(key) - count} item(s) of this name Verus has` : ", and Verus doesn't trust it under that name"})`);
    return { header: `--- the trusted items compared with ${printedPath(file)}, the plan's trusted pieces`, differences: lines };
}
return { trustItems, describeTrustItems, compareTrust };
})();

// attribute-rules.ts
const module_backends_verus_attribute_rules = (() => {
/**
 * The rules the Verus trust account reads a Rust attribute by, from its text with comments and literals masked: the
 * attribute rustc reads, whether it names one of the six linking attributes or can't be read, and whether one the build
 * alone applies is taken on trust. They are apart from the I/O around them so that they are proved with LemmaScript.
 * The proofs read strings as Unicode characters and Node reads them as UTF-16 code units. On a well-formed string the
 * two give the same booleans, the same classifications and the same returned text. An index counts characters in the
 * proofs and code units in Node, so after an astral character it differs: `segmentStart("\u{1F600}::Trait")` is 3 in
 * Lean and 4 in Node. justify.ts calls no function that takes or returns an index. The tests check lone surrogates in
 * Node.
 */
/** Whether `c` is an ASCII letter, digit or `_`, a character of an identifier's ASCII spelling. */
//@ pure
function isWordChar(c) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isWordChar(c)
    return (c >= "a" && c <= "z") || (c >= "A" && c <= "Z") || (c >= "0" && c <= "9") || c === "_";
}
/** Whether `c` is an ASCII letter or `_`, a character an identifier's ASCII spelling may start with. */
//@ pure
function isIdentStart(c) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isIdentStart(c)
    return (c >= "a" && c <= "z") || (c >= "A" && c <= "Z") || c === "_";
}
/** Whether `c` is a character JavaScript's `\s` matches, the spaces the account's readings skip. */
//@ pure
function isSpaceChar(c) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isSpaceChar(c)
    return c === " " || c === "\t" || c === "\n" || c === "\v" || c === "\f" || c === "\r" || c === "\u00a0" || c === "\u1680" ||
        (c >= "\u2000" && c <= "\u200a") || c === "\u2028" || c === "\u2029" || c === "\u202f" || c === "\u205f" || c === "\u3000" || c === "\ufeff";
}
/** Whether a raw identifier's `r#` starts at `j` of `text`: not after a word character, and before an identifier's start. */
//@ pure
function rawPrefixAt(text, j) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === rawPrefixAt(text, j)
    //@ type j nat
    return text.slice(j, j + 2) === "r#" && isIdentStart(text.slice(j + 2, j + 3)) && (j === 0 || !isWordChar(text.slice(j - 1, j)));
}
/** Whether rustc's reading keeps the character at `k` of `text`: every one but a raw identifier's `r#`. */
//@ pure
function keptAt(text, k) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === keptAt(text, k)
    //@ type k nat
    return !rawPrefixAt(text, k) && (k === 0 || !rawPrefixAt(text, k - 1));
}
/** The first `n` characters of `text` as rustc reads their names: each raw identifier by its plain name, `r#cfg` as `cfg`. */
//@ pure
function plainPrefix(text, n) {
    //@ type n nat
    //@ decreases n
    if (n === 0)
        return "";
    return plainPrefix(text, n - 1) + (keptAt(text, n - 1) ? text.slice(n - 1, n) : "");
}
/** An attribute's `text` as rustc reads its names: each raw identifier by its plain name. */
function plainAttribute(text) {
    //@ type k nat
    // Note: rustc reads `r#path` as `path`, which every rule below reads the attribute by.
    //@ ensures \result === plainPrefix(text, text.length)
    let out = "";
    let k = 0;
    while (k < text.length) {
        //@ invariant k <= text.length
        //@ invariant out === plainPrefix(text, k)
        //@ decreases text.length - k
        if (keptAt(text, k))
            out = out + text.slice(k, k + 1);
        k = k + 1;
    }
    return out;
}
/** Whether `name` stands at `i` of `text` as a whole word: no word character just before it or just after it. */
//@ pure
function wordAt(text, i, name) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === wordAt(text, i, name)
    //@ type i nat
    return text.slice(i, i + name.length) === name && (i === 0 || !isWordChar(text.slice(i - 1, i))) && !isWordChar(text.slice(i + name.length, i + name.length + 1));
}
/**
 * The name of the linking attribute, one of the six the account lists, `no_mangle`, `export_name`, `link_section`,
 * `global_allocator`, `panic_handler` or `used`, that stands at `i` of `text` as a whole word, or "".
 */
//@ pure
function linkingNameAt(text, i) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === linkingNameAt(text, i)
    //@ type i nat
    if (wordAt(text, i, "no_mangle"))
        return "no_mangle";
    if (wordAt(text, i, "export_name"))
        return "export_name";
    if (wordAt(text, i, "link_section"))
        return "link_section";
    if (wordAt(text, i, "global_allocator"))
        return "global_allocator";
    if (wordAt(text, i, "panic_handler"))
        return "panic_handler";
    if (wordAt(text, i, "used"))
        return "used";
    return "";
}
/** The linking attribute's name that stands first in `text` as a whole word, or "" when none does. */
function firstLinkingName(text) {
    //@ type i nat
    //@ ensures \result === "" ==> forall(j: nat, j < text.length ==> linkingNameAt(text, j) === "")
    //@ ensures \result !== "" ==> exists(j: nat, j < text.length && linkingNameAt(text, j) === \result && forall(k: nat, k < j ==> linkingNameAt(text, k) === ""))
    let found = "";
    let i = 0;
    while (i < text.length && found === "") {
        //@ invariant i <= text.length
        //@ invariant found === "" ==> forall(j: nat, j < i ==> linkingNameAt(text, j) === "")
        //@ invariant found !== "" ==> exists(j: nat, j < i && linkingNameAt(text, j) === found && forall(k: nat, k < j ==> linkingNameAt(text, k) === ""))
        //@ decreases text.length - i
        found = linkingNameAt(text, i);
        i = i + 1;
    }
    return found;
}
/**
 * Whether `text` from `i` reads as an attribute's path, as `^\s*(?:::\s*)?[A-Za-z_][A-Za-z0-9_]*(?:\s*::\s*[A-Za-z_][A-Za-z0-9_]*)*\s*(?:[=([{]|$)`
 * reads it: spaces, an optional leading `::`, identifiers joined by `::`, then the end or `=`, `(`, `[` or `{`. `state` is
 * 0 before the path, 1 where an identifier must start, 2 inside one and 3 in the spaces after one. readsAsPath reads it
 * with a loop.
 */
//@ pure
function pathFrom(text, i, state) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === pathFrom(text, i, state)
    //@ type i nat
    //@ decreases text.length - i
    if (i >= text.length)
        return state === 2 || state === 3;
    const c = text.slice(i, i + 1);
    if (state === 0 || state === 1) {
        if (isSpaceChar(c))
            return pathFrom(text, i + 1, state);
        if (state === 0 && text.slice(i, i + 2) === "::")
            return pathFrom(text, i + 2, 1);
        if (isIdentStart(c))
            return pathFrom(text, i + 1, 2);
        return false;
    }
    if (state === 2 && isWordChar(c))
        return pathFrom(text, i + 1, 2);
    if (isSpaceChar(c))
        return pathFrom(text, i + 1, 3);
    if (text.slice(i, i + 2) === "::")
        return pathFrom(text, i + 2, 1);
    return c === "=" || c === "(" || c === "[" || c === "{";
}
/** Whether `text` reads as an attribute's path, as pathFrom reads it from its start, in a loop, so no length exhausts the stack. */
function readsAsPath(text) {
    //@ type i nat
    // Note: the reading that runs.
    //@ ensures \result === pathFrom(text, 0, 0)
    let i = 0;
    let state = 0;
    let done = false;
    let answer = false;
    while (i < text.length && !done) {
        //@ invariant !done ==> pathFrom(text, i, state) === pathFrom(text, 0, 0)
        //@ invariant done ==> answer === pathFrom(text, 0, 0)
        //@ decreases text.length - i
        const c = text.slice(i, i + 1);
        if (state === 0 || state === 1) {
            if (isSpaceChar(c)) {
                i = i + 1;
            }
            else if (state === 0 && text.slice(i, i + 2) === "::") {
                state = 1;
                i = i + 2;
            }
            else if (isIdentStart(c)) {
                state = 2;
                i = i + 1;
            }
            else {
                answer = false;
                done = true;
                i = text.length;
            }
        }
        else if (state === 2 && isWordChar(c)) {
            i = i + 1;
        }
        else if (isSpaceChar(c)) {
            state = 3;
            i = i + 1;
        }
        else if (text.slice(i, i + 2) === "::") {
            state = 1;
            i = i + 2;
        }
        else {
            answer = c === "=" || c === "(" || c === "[" || c === "{";
            done = true;
            i = text.length;
        }
    }
    if (!done)
        answer = state === 2 || state === 3;
    return answer;
}
/**
 * Whether `text` from `i` reads as the linking attribute `name` itself, as `^\s*(?:unsafe\s*\(\s*)?<name>(?![A-Za-z0-9_])`
 * reads the whole of it: spaces, then `name` as a whole word, or `unsafe`, spaces, `(`, spaces and `name`. `state` is 0
 * before `name` or `unsafe`, 1 after `unsafe` and 2 after its `(`.
 */
//@ pure
function appliedFrom(text, i, state, name) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === appliedFrom(text, i, state, name)
    //@ type i nat
    //@ decreases text.length - i
    if (i >= text.length)
        return false;
    if (isSpaceChar(text.slice(i, i + 1)))
        return appliedFrom(text, i + 1, state, name);
    if (state === 1)
        return text.slice(i, i + 1) === "(" && appliedFrom(text, i + 1, 2, name);
    if (wordAt(text, i, name))
        return true;
    return state === 0 && text.slice(i, i + 6) === "unsafe" && appliedFrom(text, i + 6, 1, name);
}
/** Whether `text` is the linking attribute `name` itself, as appliedFrom reads it from its start, in a loop. */
function isAppliedAttribute(text, name) {
    //@ type i nat
    // Note: the reading that runs.
    //@ ensures \result === appliedFrom(text, 0, 0, name)
    let i = 0;
    let state = 0;
    let done = false;
    let answer = false;
    while (i < text.length && !done) {
        //@ invariant !done ==> appliedFrom(text, i, state, name) === appliedFrom(text, 0, 0, name)
        //@ invariant done ==> answer === appliedFrom(text, 0, 0, name)
        //@ decreases text.length - i
        const c = text.slice(i, i + 1);
        if (isSpaceChar(c)) {
            i = i + 1;
        }
        else if (state === 1 && c === "(") {
            state = 2;
            i = i + 1;
        }
        else if (state === 1) {
            answer = false;
            done = true;
            i = text.length;
        }
        else if (wordAt(text, i, name)) {
            answer = true;
            done = true;
            i = text.length;
        }
        else if (state === 0 && text.slice(i, i + 6) === "unsafe") {
            state = 1;
            i = i + 6;
        }
        else {
            answer = false;
            done = true;
            i = text.length;
        }
    }
    if (!done)
        answer = false;
    return answer;
}
/** How the attribute whose masked text between its brackets is `text` names one of the six linking attributes, or that it can't be read. */
function linkingOf(text) {
    // An attribute that names one of the six linking attributes as a whole word, or can't be read, is never classed as none
    //@ ensures \result.how === "none" ==> plainPrefix(text, text.length).indexOf("$") < 0 && forall(j: nat, j < plainPrefix(text, text.length).length ==> linkingNameAt(plainPrefix(text, text.length), j) === "")
    // Note: what is listed, and why.
    //@ ensures \result.how === "unread" <==> (plainPrefix(text, text.length).indexOf("$") >= 0 || !pathFrom(plainPrefix(text, text.length), 0, 0))
    //@ ensures \result.how === "none" || \result.how === "unread" || \result.how === "applied" || \result.how === "conditional"
    //@ ensures (\result.how === "applied" || \result.how === "conditional") ==> \result.name !== "" && exists(j: nat, j < plainPrefix(text, text.length).length && linkingNameAt(plainPrefix(text, text.length), j) === \result.name)
    //@ ensures \result.how === "applied" <==> (\result.how !== "unread" && \result.name !== "" && appliedFrom(plainPrefix(text, text.length), 0, 0, \result.name))
    const plain = plainAttribute(text);
    const readable = readsAsPath(plain);
    if (plain.indexOf("$") >= 0 || !readable)
        return { how: "unread", name: "" };
    const name = firstLinkingName(plain);
    if (name === "")
        return { how: "none", name: "" };
    const applied = isAppliedAttribute(plain, name);
    return { how: applied ? "applied" : "conditional", name };
}
/**
 * Where the head `cfg_attr(not(verus_keep_ghost),` of `text`, read from `i` with spaces between its tokens, ends: just
 * after its `,`, or -1 when `text` doesn't start so. `state` counts the tokens read: `cfg_attr`, `(`, `not`, `(`,
 * `verus_keep_ghost`, `)`, then the `,`.
 */
//@ pure
function cfgAttrHeadFrom(text, i, state) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === cfgAttrHeadFrom(text, i, state)
    //@ type i nat
    //@ decreases text.length - i
    if (i >= text.length)
        return 0 - 1;
    if (isSpaceChar(text.slice(i, i + 1)))
        return cfgAttrHeadFrom(text, i + 1, state);
    if (state === 0 && text.slice(i, i + 8) === "cfg_attr")
        return cfgAttrHeadFrom(text, i + 8, 1);
    if ((state === 1 || state === 3) && text.slice(i, i + 1) === "(")
        return cfgAttrHeadFrom(text, i + 1, state + 1);
    if (state === 2 && text.slice(i, i + 3) === "not")
        return cfgAttrHeadFrom(text, i + 3, 3);
    if (state === 4 && text.slice(i, i + 16) === "verus_keep_ghost")
        return cfgAttrHeadFrom(text, i + 16, 5);
    if (state === 5 && text.slice(i, i + 1) === ")")
        return cfgAttrHeadFrom(text, i + 1, 6);
    if (state === 6 && text.slice(i, i + 1) === ",")
        return i + 1;
    return 0 - 1;
}
/** Where the first `n` characters of `text` end once the spaces at their end are left out. */
//@ pure
function trailingEnd(text, n) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === trailingEnd(text, n)
    //@ type n nat
    //@ decreases n
    if (n === 0)
        return 0;
    if (isSpaceChar(text.slice(n - 1, n)))
        return trailingEnd(text, n - 1);
    return n;
}
/** Where the spaces at `i` of `text` end: the first index from `i` that isn't a space, or the end. */
//@ pure
function leadingEnd(text, i) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === leadingEnd(text, i)
    //@ type i nat
    //@ decreases text.length - i
    if (i >= text.length)
        return i;
    if (isSpaceChar(text.slice(i, i + 1)))
        return leadingEnd(text, i + 1);
    return i;
}
/** `text` without the spaces at its start and end, as JavaScript's `trim` leaves it. */
//@ pure
function trimmed(text) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === trimmed(text)
    return text.slice(leadingEnd(text, 0), trailingEnd(text, text.length));
}
/** Whether the attribute's `text` is one the build alone applies, and the attribute it applies. */
//@ pure
function buildOnlyOf(text) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === buildOnlyOf(text)
    const head = cfgAttrHeadFrom(text, 0, 0);
    const close = trailingEnd(text, text.length);
    if (head < 0 || close - 1 < head || text.slice(close - 1, close) !== ")")
        return { listed: false, payload: "" };
    return { listed: true, payload: trimmed(text.slice(head, close - 1)) };
}
/**
 * The attribute path that `text` from `i` starts with, as `^((?:::)?[A-Za-z_][A-Za-z0-9_]*(?:\s*::\s*[A-Za-z_][A-Za-z0-9_]*)*)`
 * reads it, with the spaces in it left out, or "" when it starts with none. `acc` is the path read so far; `state` is 0
 * at the start, 1 after a leading `::`, 2 inside an identifier, 3 in the spaces after one, and 4 after a `::` between
 * identifiers and the spaces after it.
 */
//@ pure
function pathReadFrom(text, i, state, acc) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === pathReadFrom(text, i, state, acc)
    //@ type i nat
    //@ decreases text.length - i
    if (i >= text.length)
        return state >= 2 ? acc : "";
    const c = text.slice(i, i + 1);
    if (state === 0 && text.slice(i, i + 2) === "::")
        return pathReadFrom(text, i + 2, 1, "::");
    if (state <= 1)
        return isIdentStart(c) ? pathReadFrom(text, i + 1, 2, acc + c) : "";
    if (state === 2 && isWordChar(c))
        return pathReadFrom(text, i + 1, 2, acc + c);
    if (state === 4) {
        if (isSpaceChar(c))
            return pathReadFrom(text, i + 1, 4, acc);
        return isIdentStart(c) ? pathReadFrom(text, i + 1, 2, acc + "::" + c) : acc;
    }
    if (isSpaceChar(c))
        return pathReadFrom(text, i + 1, 3, acc);
    if (text.slice(i, i + 2) === "::")
        return pathReadFrom(text, i + 2, 4, acc);
    return acc;
}
/** Whether `c` is one of the digits 0 to 9. */
//@ pure
function isDigit(c) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isDigit(c)
    return c >= "0" && c <= "9";
}
/**
 * Where the prelude path `path` starts with, `^(?:::)?(?:core|std)::prelude::(?:v1|rust_\d+)::`, ends, read from `i`, or
 * 0 when it starts with none: an attribute written by its prelude path, `::core::prelude::v1::test`, is the same one.
 * `state` is 0 at the start, 1 after a leading `::`, 2 after `core::prelude::` or `std::prelude::` and 3 in an edition's
 * digits.
 */
//@ pure
function preludeFrom(path, i, state) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === preludeFrom(path, i, state)
    //@ type i nat
    //@ decreases path.length - i
    if (i >= path.length)
        return 0;
    if (state === 0 && path.slice(i, i + 2) === "::")
        return preludeFrom(path, i + 2, 1);
    if (state <= 1 && path.slice(i, i + 15) === "core::prelude::")
        return preludeFrom(path, i + 15, 2);
    if (state <= 1 && path.slice(i, i + 14) === "std::prelude::")
        return preludeFrom(path, i + 14, 2);
    if (state === 2 && path.slice(i, i + 4) === "v1::")
        return i + 4;
    if (state === 2 && path.slice(i, i + 5) === "rust_" && isDigit(path.slice(i + 5, i + 6)))
        return preludeFrom(path, i + 6, 3);
    if (state === 3 && isDigit(path.slice(i, i + 1)))
        return preludeFrom(path, i + 1, 3);
    if (state === 3 && path.slice(i, i + 2) === "::")
        return i + 2;
    return 0;
}
/** The path of the attribute `payload` applies, its spaces and prelude path left out, or "" when it starts with none. */
//@ pure
function attributePath(payload) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === attributePath(payload)
    const path = pathReadFrom(payload, 0, 0, "");
    return path.slice(preludeFrom(path, 0, 0), path.length);
}
/** Where the head `cfg_attr(not(verus_keep_ghost),` of `text` ends, as cfgAttrHeadFrom reads it from its start, in a loop. */
function cfgAttrHeadEnd(text) {
    //@ type i nat
    // Note: the reading that runs.
    //@ ensures \result === cfgAttrHeadFrom(text, 0, 0)
    let i = 0;
    let state = 0;
    let done = false;
    let answer = 0 - 1;
    while (i < text.length && !done) {
        //@ invariant !done ==> cfgAttrHeadFrom(text, i, state) === cfgAttrHeadFrom(text, 0, 0)
        //@ invariant done ==> answer === cfgAttrHeadFrom(text, 0, 0)
        //@ decreases text.length - i
        const c = text.slice(i, i + 1);
        if (isSpaceChar(c)) {
            i = i + 1;
        }
        else if (state === 0 && text.slice(i, i + 8) === "cfg_attr") {
            state = 1;
            i = i + 8;
        }
        else if ((state === 1 || state === 3) && c === "(") {
            state = state + 1;
            i = i + 1;
        }
        else if (state === 2 && text.slice(i, i + 3) === "not") {
            state = 3;
            i = i + 3;
        }
        else if (state === 4 && text.slice(i, i + 16) === "verus_keep_ghost") {
            state = 5;
            i = i + 16;
        }
        else if (state === 5 && c === ")") {
            state = 6;
            i = i + 1;
        }
        else if (state === 6 && c === ",") {
            answer = i + 1;
            done = true;
            i = text.length;
        }
        else {
            answer = 0 - 1;
            done = true;
            i = text.length;
        }
    }
    if (!done)
        answer = 0 - 1;
    return answer;
}
/** Where the first `n` characters of `text` end without the spaces at their end, as trailingEnd reads it, in a loop. */
function trailingEndOf(text, n) {
    //@ type n nat
    //@ type k nat
    // Note: the reading that runs.
    //@ ensures \result === trailingEnd(text, n)
    let k = n;
    let done = false;
    let answer = 0;
    while (k > 0 && !done) {
        //@ invariant !done ==> trailingEnd(text, k) === trailingEnd(text, n)
        //@ invariant done ==> answer === trailingEnd(text, n)
        //@ decreases k
        if (isSpaceChar(text.slice(k - 1, k))) {
            k = k - 1;
        }
        else {
            answer = k;
            done = true;
            k = 0;
        }
    }
    if (!done)
        answer = 0;
    return answer;
}
/** Where the spaces at `i` of `text` end, as leadingEnd reads it, in a loop. */
function leadingEndOf(text, i) {
    //@ type i nat
    //@ type k nat
    // Note: the reading that runs.
    //@ ensures \result === leadingEnd(text, i)
    let k = i;
    let done = false;
    let answer = 0;
    while (k < text.length && !done) {
        //@ invariant !done ==> leadingEnd(text, k) === leadingEnd(text, i)
        //@ invariant done ==> answer === leadingEnd(text, i)
        //@ decreases text.length - k
        if (isSpaceChar(text.slice(k, k + 1))) {
            k = k + 1;
        }
        else {
            answer = k;
            done = true;
            k = text.length;
        }
    }
    if (!done)
        answer = k;
    return answer;
}
/** `text` without the spaces at its start and end, as trimmed reads it, in loops. */
function trimText(text) {
    // Note: the reading that runs.
    //@ ensures \result === trimmed(text)
    const from = leadingEndOf(text, 0);
    const to = trailingEndOf(text, text.length);
    return text.slice(from, to);
}
/** Whether the attribute's `text` is one the build alone applies, and the attribute it applies, as buildOnlyOf reads it, in loops. */
function readBuildOnly(text) {
    // Note: the reading that runs.
    //@ ensures \result === buildOnlyOf(text)
    const head = cfgAttrHeadEnd(text);
    if (head < 0)
        return { listed: false, payload: "" };
    const close = trailingEndOf(text, text.length);
    if (close - 1 < head || text.slice(close - 1, close) !== ")")
        return { listed: false, payload: "" };
    const payload = trimText(text.slice(head, close - 1));
    return { listed: true, payload };
}
/** The attribute path `text` starts with, as pathReadFrom reads it from its start, in a loop. */
function readPath(text) {
    //@ type i nat
    // Note: the reading that runs.
    //@ ensures \result === pathReadFrom(text, 0, 0, "")
    let i = 0;
    let state = 0;
    let acc = "";
    let done = false;
    let answer = "";
    while (i < text.length && !done) {
        //@ invariant !done ==> pathReadFrom(text, i, state, acc) === pathReadFrom(text, 0, 0, "")
        //@ invariant done ==> answer === pathReadFrom(text, 0, 0, "")
        //@ decreases text.length - i
        const c = text.slice(i, i + 1);
        if (state === 0 && text.slice(i, i + 2) === "::") {
            state = 1;
            acc = "::";
            i = i + 2;
        }
        else if (state <= 1) {
            if (isIdentStart(c)) {
                state = 2;
                acc = acc + c;
                i = i + 1;
            }
            else {
                answer = "";
                done = true;
                i = text.length;
            }
        }
        else if (state === 2 && isWordChar(c)) {
            acc = acc + c;
            i = i + 1;
        }
        else if (state === 4) {
            if (isSpaceChar(c)) {
                i = i + 1;
            }
            else if (isIdentStart(c)) {
                state = 2;
                acc = acc + "::" + c;
                i = i + 1;
            }
            else {
                answer = acc;
                done = true;
                i = text.length;
            }
        }
        else if (isSpaceChar(c)) {
            state = 3;
            i = i + 1;
        }
        else if (text.slice(i, i + 2) === "::") {
            state = 4;
            i = i + 2;
        }
        else {
            answer = acc;
            done = true;
            i = text.length;
        }
    }
    if (!done)
        answer = state >= 2 ? acc : "";
    return answer;
}
/** Where the prelude path `path` starts with ends, as preludeFrom reads it from its start, in a loop. */
function preludeEnd(path) {
    //@ type i nat
    // Note: the reading that runs.
    //@ ensures \result === preludeFrom(path, 0, 0)
    let i = 0;
    let state = 0;
    let done = false;
    let answer = 0;
    while (i < path.length && !done) {
        //@ invariant !done ==> preludeFrom(path, i, state) === preludeFrom(path, 0, 0)
        //@ invariant done ==> answer === preludeFrom(path, 0, 0)
        //@ decreases path.length - i
        if (state === 0 && path.slice(i, i + 2) === "::") {
            state = 1;
            i = i + 2;
        }
        else if (state <= 1 && path.slice(i, i + 15) === "core::prelude::") {
            state = 2;
            i = i + 15;
        }
        else if (state <= 1 && path.slice(i, i + 14) === "std::prelude::") {
            state = 2;
            i = i + 14;
        }
        else if (state === 2 && path.slice(i, i + 4) === "v1::") {
            answer = i + 4;
            done = true;
            i = path.length;
        }
        else if (state === 2 && path.slice(i, i + 5) === "rust_" && isDigit(path.slice(i + 5, i + 6))) {
            state = 3;
            i = i + 6;
        }
        else if (state === 3 && isDigit(path.slice(i, i + 1))) {
            i = i + 1;
        }
        else if (state === 3 && path.slice(i, i + 2) === "::") {
            answer = i + 2;
            done = true;
            i = path.length;
        }
        else {
            answer = 0;
            done = true;
            i = path.length;
        }
    }
    if (!done)
        answer = 0;
    return answer;
}
/** The path of the attribute `payload` applies, as attributePath reads it, in loops. */
function attributePathOf(payload) {
    // Note: the reading that runs.
    //@ ensures \result === attributePath(payload)
    const path = readPath(payload);
    const from = preludeEnd(path);
    return path.slice(from, path.length);
}
/**
 * Whether `path` names one of rustc's own attributes that can drop the item or a statement (`cfg`, `test`), give a module
 * another file (`path`), or change what the item links as or how it is laid out.
 */
//@ pure
function isBuiltinAttribute(path) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isBuiltinAttribute(path)
    return path === "cfg" || path === "cfg_attr" || path === "path" || path === "test" || path === "bench" || path === "ignore" ||
        path === "should_panic" || path === "automatically_derived" || path === "macro_export" || path === "proc_macro" ||
        path === "proc_macro_derive" || path === "proc_macro_attribute" || path === "export_name" || path === "link_section" ||
        path === "no_mangle" || path === "used" || path === "link" || path === "link_name" || path === "link_ordinal" ||
        path === "repr" || path === "target_feature" || path === "global_allocator" || path === "panic_handler" ||
        path === "instruction_set" || path === "naked" || path === "unsafe";
}
/** How deep in brackets `text` is after its first `n` characters: each `(`, `[` or `{` one deeper, each `)`, `]` or `}` one less. */
//@ pure
function depthAfter(text, n) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === depthAfter(text, n)
    //@ type n nat
    //@ decreases n
    if (n === 0)
        return 0;
    const c = text.slice(n - 1, n);
    if (c === "(" || c === "[" || c === "{")
        return depthAfter(text, n - 1) + 1;
    if (c === ")" || c === "]" || c === "}")
        return depthAfter(text, n - 1) - 1;
    return depthAfter(text, n - 1);
}
/** Whether `payload` holds a `,` outside every bracket, so that it names more than one attribute. */
function hasTopLevelComma(payload) {
    //@ type i nat
    //@ ensures \result <==> exists(j: nat, j < payload.length && payload.slice(j, j + 1) === "," && depthAfter(payload, j) === 0)
    let depth = 0;
    let comma = false;
    let i = 0;
    while (i < payload.length && !comma) {
        //@ invariant i <= payload.length
        //@ invariant depth === depthAfter(payload, i)
        //@ invariant comma <==> exists(j: nat, j < i && payload.slice(j, j + 1) === "," && depthAfter(payload, j) === 0)
        //@ decreases payload.length - i
        const c = payload.slice(i, i + 1);
        if (c === "," && depth === 0)
            comma = true;
        if (c === "(" || c === "[" || c === "{")
            depth = depth + 1;
        if (c === ")" || c === "]" || c === "}")
            depth = depth - 1;
        i = i + 1;
    }
    return comma;
}
/** Where the last segment of `text` from `i` starts, `start` so far: just after the last `::`, read from the left as `split` does. */
//@ pure
function segmentStartFrom(text, i, start) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === segmentStartFrom(text, i, start)
    //@ type i nat
    //@ decreases text.length - i
    if (i >= text.length)
        return start;
    if (text.slice(i, i + 2) === "::")
        return segmentStartFrom(text, i + 2, i + 2);
    return segmentStartFrom(text, i + 1, start);
}
/**
 * The last segment of a trait or type written in source, as the TRUSTED comment names it: generics left out, the text
 * after its last `::`, and a raw identifier by its plain name; `core::cmp::PartialEq<Q>` is `PartialEq`.
 */
//@ pure
function lastSegment(text) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === lastSegment(text)
    const angle = text.indexOf("<");
    const generic = angle >= 0 ? text.slice(0, angle) : text;
    const cut = trimmed(generic);
    const last = trimmed(cut.slice(segmentStartFrom(cut, 0, 0), cut.length));
    return last.slice(0, 2) === "r#" ? last.slice(2, last.length) : last;
}
/** The last segments of the comma-separated entries of `text` from `i`, the current one starting at `start`, the empty ones left out. */
//@ pure
function entryNamesFrom(text, i, start) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === entryNamesFrom(text, i, start)
    //@ type i nat
    //@ decreases text.length - i
    if (i >= text.length) {
        const lastName = lastSegment(text.slice(start, text.length));
        return lastName === "" ? [] : [lastName];
    }
    if (text.slice(i, i + 1) !== ",")
        return entryNamesFrom(text, i + 1, start);
    const name = lastSegment(text.slice(start, i));
    const rest = entryNamesFrom(text, i + 1, i + 1);
    return name === "" ? rest : [name].concat(rest);
}
/**
 * The names the TRUSTED comment of an item the build alone applies `payload` to must mention: for a `derive`, each trait
 * it derives (`derive(Deserialize)` is `Deserialize`), and otherwise the last segment of the attribute's `path`.
 */
//@ pure
function buildOnlyNames(payload, path) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === buildOnlyNames(payload, path)
    const paren = payload.indexOf("(");
    if (path === "derive" && paren >= 0 && paren < payload.length - 1 && payload.slice(payload.length - 1, payload.length) === ")") {
        const derived = entryNamesFrom(payload.slice(paren + 1, payload.length - 1), 0, 0);
        if (derived.length > 0)
            return derived;
    }
    return [path === "" ? "?" : lastSegment(path)];
}
/** Where the last segment of `text` starts, as segmentStartFrom reads it from its start, in a loop. */
function segmentStart(text) {
    //@ type i nat
    // Note: the reading that runs.
    //@ ensures \result === segmentStartFrom(text, 0, 0)
    let i = 0;
    let start = 0;
    while (i < text.length) {
        //@ invariant segmentStartFrom(text, i, start) === segmentStartFrom(text, 0, 0)
        //@ decreases text.length - i
        if (text.slice(i, i + 2) === "::") {
            start = i + 2;
            i = i + 2;
        }
        else {
            i = i + 1;
        }
    }
    return start;
}
/** The last segment of a trait or type written in source, as lastSegment reads it, in loops. */
function lastSegmentOf(text) {
    // Note: the reading that runs.
    //@ ensures \result === lastSegment(text)
    const angle = text.indexOf("<");
    const generic = angle >= 0 ? text.slice(0, angle) : text;
    const cut = trimText(generic);
    const from = segmentStart(cut);
    const last = trimText(cut.slice(from, cut.length));
    return last.slice(0, 2) === "r#" ? last.slice(2, last.length) : last;
}
/** The last segments of the comma-separated entries of `text`, the empty ones left out, as entryNamesFrom reads them, in a loop. */
function entryNames(text) {
    //@ type i nat
    // Note: the reading that runs.
    //@ ensures \result === entryNamesFrom(text, 0, 0)
    const names = [];
    let start = 0;
    let i = 0;
    while (i < text.length) {
        //@ invariant names.concat(entryNamesFrom(text, i, start)) === entryNamesFrom(text, 0, 0)
        //@ decreases text.length - i
        if (text.slice(i, i + 1) === ",") {
            const name = lastSegmentOf(text.slice(start, i));
            if (name !== "")
                names.push(name);
            start = i + 1;
        }
        i = i + 1;
    }
    const lastName = lastSegmentOf(text.slice(start, text.length));
    if (lastName !== "")
        names.push(lastName);
    return names;
}
/** The names the TRUSTED comment of a build-only attribute must mention, as buildOnlyNames reads them, in loops. */
function namesOf(payload, path) {
    // Note: the reading that runs.
    //@ ensures \result === buildOnlyNames(payload, path)
    const paren = payload.indexOf("(");
    if (path === "derive" && paren >= 0 && paren < payload.length - 1 && payload.slice(payload.length - 1, payload.length) === ")") {
        const derived = entryNames(payload.slice(paren + 1, payload.length - 1));
        if (derived.length > 0)
            return derived;
    }
    if (path === "")
        return ["?"];
    const last = lastSegmentOf(path);
    return [last];
}
/**
 * Why the attribute `payload`, which the build alone applies to what follows it, can't be taken on trust, or "" when it
 * can: "several" when it names more than one attribute or none, "builtin" when it is one of rustc's own, and
 * "statement" when it isn't on an item, so it could change a statement or an expression.
 */
function buildOnlyRefusal(payload, path, onItem) {
    // A build-only attribute that is rustc's own, names several attributes or none, or isn't on an item is refused
    //@ ensures \result === "" <==> (!exists(j: nat, j < payload.length && payload.slice(j, j + 1) === "," && depthAfter(payload, j) === 0) && payload !== "" && path !== "" && !isBuiltinAttribute(path) && onItem)
    // Note: which refusal it is.
    //@ ensures \result === "several" <==> (exists(j: nat, j < payload.length && payload.slice(j, j + 1) === "," && depthAfter(payload, j) === 0) || payload === "" || path === "")
    //@ ensures \result === "builtin" <==> (!exists(j: nat, j < payload.length && payload.slice(j, j + 1) === "," && depthAfter(payload, j) === 0) && payload !== "" && path !== "" && isBuiltinAttribute(path))
    //@ ensures \result === "statement" <==> (!exists(j: nat, j < payload.length && payload.slice(j, j + 1) === "," && depthAfter(payload, j) === 0) && payload !== "" && path !== "" && !isBuiltinAttribute(path) && !onItem)
    if (hasTopLevelComma(payload) || payload === "" || path === "")
        return "several";
    if (isBuiltinAttribute(path))
        return "builtin";
    if (!onItem)
        return "statement";
    return "";
}
/** Whether `name` stands in `text` as a whole word, as `(?<![A-Za-z0-9_])<name>(?![A-Za-z0-9_])` finds it. */
function mentions(text, name) {
    //@ type i nat
    //@ ensures \result <==> exists(j: nat, j <= text.length && wordAt(text, j, name))
    let found = false;
    let i = 0;
    while (i <= text.length && !found) {
        //@ invariant i <= text.length + 1
        //@ invariant found <==> exists(j: nat, j < i && wordAt(text, j, name))
        //@ decreases text.length + 1 - i
        if (wordAt(text, i, name))
            found = true;
        i = i + 1;
    }
    return found;
}
/** Whether `comment` mentions each of `names` as a whole word. */
function mentionsAll(comment, names) {
    //@ type k nat
    //@ ensures \result <==> forall(j: nat, j < names.length ==> exists(i: nat, i <= comment.length && wordAt(comment, i, names[j])))
    let all = true;
    let k = 0;
    while (k < names.length && all) {
        //@ invariant k <= names.length
        //@ invariant all <==> forall(j: nat, j < k ==> exists(i: nat, i <= comment.length && wordAt(comment, i, names[j])))
        //@ decreases names.length - k
        if (!mentions(comment, names[k]))
            all = false;
        k = k + 1;
    }
    return all;
}
/**
 * Whether an attribute the build alone applies is taken on trust: it isn't refused (`refusal` is ""), and one of the
 * TRUSTED `comments` on its item mentions each of the `names` it must.
 */
function takenOnTrust(refusal, comments, names) {
    //@ type k nat
    // A build-only attribute is taken on trust only when it isn't refused and one TRUSTED comment on its item names it
    //@ ensures \result <==> (refusal === "" && exists(c: nat, c < comments.length && forall(j: nat, j < names.length ==> exists(i: nat, i <= comments[c].length && wordAt(comments[c], i, names[j])))))
    if (refusal !== "")
        return false;
    let any = false;
    let k = 0;
    while (k < comments.length && !any) {
        //@ invariant k <= comments.length
        //@ invariant any <==> exists(c: nat, c < k && forall(j: nat, j < names.length ==> exists(i: nat, i <= comments[c].length && wordAt(comments[c], i, names[j]))))
        //@ decreases comments.length - k
        if (mentionsAll(comments[k], names))
            any = true;
        k = k + 1;
    }
    return any;
}
// pdd_spot: rustc reads a raw identifier by its plain name.
//@ ensures \result === "cfg(a)"
function spotRawIdentifierPlain() {
    return plainAttribute("r#cfg(a)");
}
// pdd_spot: an r# after a word character is no raw identifier's.
//@ ensures \result === "br#x"
function spotRawAfterWordKept() {
    return plainAttribute("br#x");
}
// pdd_spot: a linking attribute written raw is the linking attribute itself.
//@ ensures \result === "applied"
function spotRawUsedApplied() {
    const found = linkingOf("r#used");
    return found.how;
}
// pdd_spot: a linking attribute inside unsafe(…) is the linking attribute itself.
//@ ensures \result === "applied"
function spotUnsafeUsedApplied() {
    const found = linkingOf("unsafe(used)");
    return found.how;
}
// pdd_spot: a linking attribute through cfg_attr is listed, though the build may not apply it.
//@ ensures \result === "conditional"
function spotCfgAttrUsedConditional() {
    const found = linkingOf("cfg_attr(a,used)");
    return found.how;
}
// pdd_spot: an attribute a macro's variable stands for can't be read, so it is listed.
//@ ensures \result === "unread"
function spotMacroVariableUnread() {
    const found = linkingOf("$a");
    return found.how;
}
// pdd_spot: a longer name that holds a linking attribute's is none.
//@ ensures \result === "none"
function spotUnusedNone() {
    const found = linkingOf("unused");
    return found.how;
}
// pdd_spot: the build-only head is read with spaces between its tokens, and the payload trimmed.
//@ ensures \result === "x"
function spotBuildOnlyPayload() {
    const found = readBuildOnly("cfg_attr( not(verus_keep_ghost) , x )");
    return found.payload;
}
// pdd_spot: a path written by its prelude path is the attribute itself.
//@ ensures \result === "test"
function spotPreludePath() {
    return attributePathOf("::std::prelude::v1::test");
}
// pdd_spot: rustc's own path attribute is refused as built in.
//@ ensures \result === "builtin"
function spotPathRefused() {
    return buildOnlyRefusal("path = x", "path", true);
}
// pdd_spot: an attribute that names two attributes is refused.
//@ ensures \result === "several"
function spotTwoAttributesRefused() {
    return buildOnlyRefusal("a, b", "a", true);
}
// pdd_spot: a comma inside brackets names one attribute only, and a framework's macro on an item may be trusted.
//@ ensures \result === ""
function spotBracketedCommaKept() {
    return buildOnlyRefusal("x(a, b)", "x", true);
}
// pdd_spot: a derive names each trait it derives by its last segment, generics left out.
//@ ensures \result.length === 2 && \result[0] === "B" && \result[1] === "C"
function spotDeriveNames() {
    return namesOf("derive(a::B, C<T>)", "derive");
}
// pdd_spot: a TRUSTED comment that names the attribute takes it on trust.
//@ ensures \result === true
function spotNamedTaken() {
    return takenOnTrust("", ["// TRUSTED: x"], ["x"]);
}
// pdd_spot: a TRUSTED comment that doesn't name the attribute takes nothing on trust.
//@ ensures \result === false
function spotUnnamedNotTaken() {
    return takenOnTrust("", ["// TRUSTED: r"], ["path"]);
}
// pdd_spot: a refused attribute is never taken on trust, whatever its comment says.
//@ ensures \result === false
function spotRefusedNotTaken() {
    return takenOnTrust("builtin", ["// TRUSTED: path"], ["path"]);
}
// pdd_spot: comments that each name some of the attribute's names, none of them all, take nothing on trust.
//@ ensures \result === false
function spotSplitNamesNotTaken() {
    return takenOnTrust("", ["// TRUSTED: B", "// TRUSTED: C"], ["B", "C"]);
}
// pdd_spot: each of rustc's own attributes that can drop an item, give a module another file, or change what it links as is built in.
//@ ensures \result === true
function spotEveryBuiltin() {
    return isBuiltinAttribute("cfg") &&
        isBuiltinAttribute("cfg_attr") &&
        isBuiltinAttribute("path") &&
        isBuiltinAttribute("test") &&
        isBuiltinAttribute("bench") &&
        isBuiltinAttribute("ignore") &&
        isBuiltinAttribute("should_panic") &&
        isBuiltinAttribute("automatically_derived") &&
        isBuiltinAttribute("macro_export") &&
        isBuiltinAttribute("proc_macro") &&
        isBuiltinAttribute("proc_macro_derive") &&
        isBuiltinAttribute("proc_macro_attribute") &&
        isBuiltinAttribute("export_name") &&
        isBuiltinAttribute("link_section") &&
        isBuiltinAttribute("no_mangle") &&
        isBuiltinAttribute("used") &&
        isBuiltinAttribute("link") &&
        isBuiltinAttribute("link_name") &&
        isBuiltinAttribute("link_ordinal") &&
        isBuiltinAttribute("repr") &&
        isBuiltinAttribute("target_feature") &&
        isBuiltinAttribute("global_allocator") &&
        isBuiltinAttribute("panic_handler") &&
        isBuiltinAttribute("instruction_set") &&
        isBuiltinAttribute("naked") &&
        isBuiltinAttribute("unsafe");
}
// pdd_spot: each linking attribute's name, standing alone, reads as that linking attribute.
//@ ensures \result === true
function spotEveryLinkingName() {
    return linkingNameAt("no_mangle", 0) === "no_mangle" &&
        linkingNameAt("export_name", 0) === "export_name" &&
        linkingNameAt("link_section", 0) === "link_section" &&
        linkingNameAt("global_allocator", 0) === "global_allocator" &&
        linkingNameAt("panic_handler", 0) === "panic_handler" &&
        linkingNameAt("used", 0) === "used";
}
// pdd_spot: the character classes' edges: a to z, A to Z and _ start an identifier, 0 to 9 are digits and word characters but start none, and JavaScript's whitespace, U+1680 to U+FEFF included, is space.
//@ ensures \result === true
function spotCharacterClasses() {
    return isIdentStart("a") && isIdentStart("z") && isIdentStart("A") && isIdentStart("Z") && isIdentStart("_") &&
        !isIdentStart("0") && !isIdentStart("9") && !isIdentStart("$") && !isIdentStart("{") &&
        isWordChar("0") && isWordChar("9") && isWordChar("z") && !isWordChar("$") && !isWordChar(":") &&
        isDigit("0") && isDigit("9") && !isDigit("a") && !isDigit("/") &&
        isSpaceChar(" ") && isSpaceChar("\u1680") && isSpaceChar("\u2000") && isSpaceChar("\u200a") && isSpaceChar("\u2028") &&
        isSpaceChar("\u3000") && isSpaceChar("\ufeff") && !isSpaceChar("\u200b") && !isSpaceChar("a");
}
// pdd_spot: a raw identifier after a bracket is read by its plain name too.
//@ ensures \result === "x(cfg)"
function spotRawAfterBracket() {
    return plainAttribute("x(r#cfg)");
}
return { isWordChar, isIdentStart, isSpaceChar, rawPrefixAt, keptAt, plainPrefix, plainAttribute, wordAt, linkingNameAt, firstLinkingName, pathFrom, readsAsPath, appliedFrom, isAppliedAttribute, linkingOf, cfgAttrHeadFrom, trailingEnd, leadingEnd, trimmed, buildOnlyOf, pathReadFrom, isDigit, preludeFrom, attributePath, cfgAttrHeadEnd, trailingEndOf, leadingEndOf, trimText, readBuildOnly, readPath, preludeEnd, attributePathOf, isBuiltinAttribute, depthAfter, hasTopLevelComma, segmentStartFrom, lastSegment, entryNamesFrom, buildOnlyNames, segmentStart, lastSegmentOf, entryNames, namesOf, buildOnlyRefusal, mentions, mentionsAll, takenOnTrust, spotRawIdentifierPlain, spotRawAfterWordKept, spotRawUsedApplied, spotUnsafeUsedApplied, spotCfgAttrUsedConditional, spotMacroVariableUnread, spotUnusedNone, spotBuildOnlyPayload, spotPreludePath, spotPathRefused, spotTwoAttributesRefused, spotBracketedCommaKept, spotDeriveNames, spotNamedTaken, spotUnnamedNotTaken, spotRefusedNotTaken, spotSplitNamesNotTaken, spotEveryBuiltin, spotEveryLinkingName, spotCharacterClasses, spotRawAfterBracket };
})();

// justify.ts
const module_backends_verus_justify = (() => {
const { existsSync, realpathSync } = node_fs;
const { readFile } = node_fs_promises;
const { basename, dirname, isAbsolute, join, relative, resolve, sep } = node_path;
const { attributePathOf, buildOnlyRefusal, firstLinkingName, lastSegmentOf, linkingOf, mentions, namesOf, plainAttribute, readBuildOnly, takenOnTrust } = module_backends_verus_attribute_rules;
const { closingBracket, lineOf, verusBlocks } = module_backends_verus_rust_text_rules;
const { attributes, maskRust, wordEndingAt } = module_backends_verus_rusttext;
const { friendlyName } = module_backends_verus_vir;
const { printedPath } = module_workflows_lib_printed_path;
/**
 * Whether every assumption a crate's proofs rest on carries its reason where it is written: a `// TRUSTED: <why>` comment
 * in the comments and attributes directly above it, the way Rust's `// SAFETY:` comment sits above an `unsafe` block.
 * The assumptions are what Verus's own log shows it trusting, each where Verus or rustc places it: a trait impl Verus
 * ignores and verified code reaches is placed by rustc (`--log impl-names`), at the impl, or at the derive or macro that
 * wrote it; a `Drop` impl Verus ignores on a type verified code can hold is found by the type's name; and each
 * `external_trait_specification`, each attribute the build alone applies, and each build script is read from the source.
 * Each trusted item has a TRUSTED line of its own, and a TRUSTED comment that sits on none of them is a mistake too.
 */
async function readSource(path) {
    const text = await readFile(path, "utf8");
    const { code, comments } = maskRust(text);
    const covered = new Uint8Array(code.length);
    for (const attribute of attributes(code))
        covered.fill(1, attribute.start, attribute.end);
    const attributeOnly = new Set();
    let start = 0;
    code.split("\n").forEach((line, index) => {
        let any = false;
        let other = false;
        for (let at = 0; at < line.length; at++) {
            if (covered[start + at])
                any = true;
            else if (!/\s/.test(line[at]))
                other = true;
        }
        if (any && !other)
            attributeOnly.add(index + 1);
        start += line.length + 1;
    });
    return { path, text, code, comments, verus: verusBlocks(code), attributeOnly };
}
/** A TRUSTED comment: `// TRUSTED: <why>`, or `// TRUSTED(<trait>): <why>` for one of several impls written at one place. */
const trustedComment = /^\/\/\s*TRUSTED(?:\([^)]*\))?:\s*\S/;
/** The trait a `// TRUSTED(<trait>): …` comment names, spaces and a leading `::` left out, or none for a plain one. */
const trustedTag = (comment) => /^\/\/\s*TRUSTED\(([^)]*)\):/.exec(comment.text.trim())?.[1].replace(/\s+/g, "").replace(/^::/, "");
/** Whether line `at` of `source` holds comments only, or attributes only. */
const aboveCode = (source, at) => source.attributeOnly.has(at) || (source.code.split("\n")[at - 1]?.trim() === "" && source.text.split("\n")[at - 1]?.trim() !== "");
/** The first line of the block of comment and attribute lines directly above `line`; a blank line or code ends it. */
function blockTop(source, line) {
    let top = line;
    for (let at = line - 1; at >= 1 && aboveCode(source, at); at--)
        top = at;
    return top;
}
/** The line of the item a place inside its attributes or comments belongs to: a derive's own place is the type it is on. */
function itemLine(source, line) {
    const last = source.text.split("\n").length;
    let at = line;
    while (at < last && aboveCode(source, at))
        at++;
    return at;
}
/** The TRUSTED comments of `source` between lines `top` and `line`, inclusive. */
const trustedBetween = (source, top, line) => source.comments.filter(comment => comment.lineComment && comment.line >= top && comment.line <= line && trustedComment.test(comment.text.trim()));
const inVerus = (source, at) => source.verus.some(block => block.start <= at && at < block.end);
/** The line each offset of `code` is on, found by a binary search over where its lines start. */
function lineStarts(code) {
    const starts = [0];
    for (let at = code.indexOf("\n"); at >= 0; at = code.indexOf("\n", at + 1))
        starts.push(at + 1);
    return offset => {
        let low = 0;
        let high = starts.length - 1;
        while (low < high) {
            const middle = (low + high + 1) >> 1;
            if (starts[middle] <= offset)
                low = middle;
            else
                high = middle - 1;
        }
        return low + 1;
    };
}
/** Whether the attribute at `start` of masked `code` is an inner one, `#![…]`, spaces allowed between `#` and `!` as rustc allows them. */
function isInnerAttribute(code, start) {
    const inner = /#\s*!/y;
    inner.lastIndex = start;
    return inner.test(code);
}
const externalAttribute = /^\s*verifier\s*(?:::\s*external|\(\s*external\s*\))\s*$/;
/** The stretches of `source` Verus skips inside `verus!`: each item marked `#[verifier::external]`, a module's whole body included. */
function externalRegions(source) {
    const regions = [];
    for (const attribute of attributes(source.code)) {
        if (!externalAttribute.test(plainAttribute(attribute.inner)))
            continue;
        const start = pastAttributes(source.code, attribute.end);
        let end = start;
        let depth = 0;
        for (; end < source.code.length; end++) {
            const char = source.code[end];
            if (char === "(" || char === "[" || char === "<")
                depth++;
            else if (char === ")" || char === "]" || char === ">")
                depth--;
            else if (char === ";" && depth <= 0) {
                end++;
                break;
            }
            else if (char === "{") {
                end = closingBracket(source.code, end);
                break;
            }
        }
        regions.push({ start: attribute.start, end });
    }
    return regions;
}
/** The names `source` imports a trait or anything else under: `use core::ops::Drop as Gone;` makes `Gone` mean `Drop`. */
function importAliases(source) {
    const aliases = new Map();
    for (const statement of source.code.matchAll(/\buse\b([^;]*);/g)) {
        for (const rename of statement[1].matchAll(/([A-Za-z_][A-Za-z0-9_]*)\s+as\s+([A-Za-z_][A-Za-z0-9_]*)/g))
            aliases.set(rename[2], rename[1]);
    }
    return aliases;
}
/**
 * Each impl header of `source` that implements a trait: where it is, the trait's last segment (an alias `use` makes is
 * read back to the trait's own name), the self type, and whether Verus skips it: outside `verus!`, or inside an item
 * marked `#[verifier::external]`, such as a whole module.
 */
function traitImpls(source) {
    const found = [];
    const regions = externalRegions(source);
    const aliases = importAliases(source);
    const code = source.code;
    const lines = lineStarts(code);
    for (const match of code.matchAll(/\bimpl\b/g)) {
        // What comes before it, read backwards: nothing, a `;`, a brace, an attribute's `]`, or `unsafe` or `default`.
        let back = match.index - 1;
        while (back >= 0 && /\s/.test(code[back]))
            back--;
        const word = wordEndingAt(code, back);
        if (!(back < 0 || ";{}]".includes(code[back]) || word === "unsafe" || word === "default"))
            continue;
        let at = match.index + 4;
        while (/\s/.test(source.code[at] ?? ""))
            at++;
        if (source.code[at] === "<") {
            let depth = 0;
            for (; at < source.code.length; at++) {
                if (source.code[at] === "<")
                    depth++;
                else if (source.code[at] === ">" && --depth === 0) {
                    at++;
                    break;
                }
            }
        }
        let end = at;
        while (end < code.length && code[end] !== "{" && code[end] !== ";")
            end++;
        const header = code.slice(at, end);
        const split = /^(.*?)\bfor\b(.*)$/s.exec(header);
        if (!split)
            continue;
        const line = lines(match.index);
        const external = regions.some(region => region.start <= match.index && match.index < region.end);
        const written = lastSegmentOf(split[1].replace(/^\s*!/, ""));
        const where = /\bwhere\b/.exec(split[2]);
        found.push({ at: match.index, line, trait: aliases.get(written) ?? written, self: (where === null ? split[2] : split[2].slice(0, where.index)).trim(), outside: !inVerus(source, match.index) || external });
    }
    return found;
}
/** Where the item after offset `at` of `code` starts: past the whitespace and the outer attributes before it, each read to its closing bracket. */
function pastAttributes(code, at) {
    for (;;) {
        while (at < code.length && /\s/.test(code[at]))
            at++;
        const outer = /^#\s*\[/.exec(code.slice(at, at + 64));
        if (!outer)
            return at;
        at = closingBracket(code, at + outer[0].length - 1);
    }
}
/**
 * Each `#[cfg_attr(not(verus_keep_ghost), <attribute>)]` of `source` inside `verus!`: an attribute the build applies and
 * Verus never sees, such as a UI framework's `component` macro, which rewrites the item in the shipped build only. One
 * on an item (a function, a type, a module, a static or a const), naming one attribute that isn't rustc's own, may be
 * taken on trust; any other is `refused`: one that names several, one of rustc's own attributes, or one on a statement
 * or an expression. One outside `verus!` is never one of these, so it stays a difference between the two expansions.
 * `names` are what the item's TRUSTED comment must mention: the attribute path's last segment, or for a `derive`, each
 * trait it derives (`derive(Deserialize)` is `Deserialize`).
 */
function buildOnlyAttributes(source) {
    const found = [];
    for (const attribute of attributes(source.code)) {
        if (isInnerAttribute(source.code, attribute.start) || !inVerus(source, attribute.start))
            continue;
        const listed = readBuildOnly(plainAttribute(attribute.inner));
        if (!listed.listed)
            continue;
        const payload = listed.payload;
        const path = attributePathOf(payload);
        const start = pastAttributes(source.code, attribute.end);
        const item = /^(?:pub(?:\s*\([^)]*\))?\s+)?(?:(?:const|async|unsafe|extern\s+"[^"]*")\s+)*(?:fn|struct|enum|union|trait|type|mod|static|const)\s+([A-Za-z_][A-Za-z0-9_]*)/.exec(source.code.slice(start));
        const refusal = buildOnlyRefusal(payload, path, item !== null);
        const refused = refusal === "several" ? "it names more than one attribute, or none"
            : refusal === "builtin" ? `#[${path}] is rustc's own attribute, not a framework's macro`
                : refusal === "statement" ? "it isn't on an item (a function, a type, a module, a static or a const), so it could change a statement or an expression"
                    : undefined;
        const names = namesOf(payload, path);
        found.push({ start: attribute.start, end: attribute.end, attribute: payload.replace(/\s+/g, " "), names, item: item?.[1] ?? "?", line: lineOf(source.code, item ? start + item[0].length - item[1].length : attribute.end), ...refused === undefined ? {} : { refused } });
    }
    return found;
}
/** The build-only attributes of `sources` that aren't refused and whose item carries a TRUSTED comment naming the attribute: the ones the account takes on trust, and the expansions may differ by. */
function listedBuildOnlyAttributes(sources) {
    return sources.flatMap(source => buildOnlyAttributes(source)
        .filter(found => found.refused === undefined && takenOnTrust("", trustedBetween(source, blockTop(source, found.line), found.line).map(comment => comment.text), found.names))
        .map(found => ({ source, ...found })));
}
/**
 * Each `#[cfg(not(verus_keep_ghost))] mod <name>` of `source`: a module only the build compiles, such as glue a pinned
 * Verus can't compile. Verified code can't reach it; the expansions check that it stays out of every name and trait
 * verified code uses, and its TRUSTED comment lists it as unverified code.
 */
function buildOnlyModules(source) {
    const found = [];
    for (const attribute of attributes(source.code)) {
        if (isInnerAttribute(source.code, attribute.start) || !/^\s*cfg\s*\(\s*not\s*\(\s*verus_keep_ghost\s*\)\s*\)\s*$/.test(plainAttribute(attribute.inner)))
            continue;
        const start = pastAttributes(source.code, attribute.end);
        const item = /^(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*[;{]/.exec(source.code.slice(start));
        if (item)
            found.push({ name: item[1], line: lineOf(source.code, start + item[0].indexOf(item[1], 3)) });
    }
    return found;
}
/** The build-only modules of `sources` whose declaration carries a TRUSTED comment, by name, with how many of each. */
function listedBuildOnlyModules(sources) {
    const names = new Map();
    for (const source of sources) {
        for (const found of buildOnlyModules(source)) {
            if (trustedBetween(source, blockTop(source, found.line), found.line).length)
                names.set(found.name, (names.get(found.name) ?? 0) + 1);
        }
    }
    return names;
}
/**
 * Whether the attribute at `start` of `source`, with text `inner`, is Verus's trigger for a quantifier, as in
 * `forall|i: int, j: int| #![trigger es[i], es[j]] …`: an inner attribute inside `verus!`, whose text starts with the word
 * `trigger`, right after the `|` that ends a quantifier's binders or right after another of the quantifier's triggers, as
 * Verus chains them (`#![trigger a[i]] #![trigger b[j]]`), comments and spaces between. Verus reads its terms as the
 * quantifier's own expressions, so it links and installs nothing. The same text anywhere else is no attribute rustc
 * reads, and stays unread.
 */
function quantifierTrigger(source, start, inner) {
    if (!isInnerAttribute(source.code, start) || !inVerus(source, start) || !/^\s*trigger(?![A-Za-z0-9_])/.test(plainAttribute(inner)))
        return false;
    let before = start - 1;
    while (before >= 0 && /\s/.test(source.code[before]))
        before--;
    if (before >= 0 && source.code[before] === "|")
        return true;
    const previous = before >= 0 && source.code[before] === "]" ? attributes(source.code).find(attribute => attribute.end === before + 1) : undefined;
    return previous !== undefined && quantifierTrigger(source, previous.start, previous.inner);
}
/**
 * Each attribute of `source` that links or installs its item by other means than its name (`#[no_mangle]`,
 * `#[export_name]`, `#[link_section]`, `#[global_allocator]`, `#[panic_handler]`, `#[used]`): it can change what verified
 * code does at link or run time, so it is trust. An attribute counts wherever such a name stands in it as a whole word,
 * so one written with a raw identifier (`#[r#no_mangle]`), inside `unsafe(…)`, applied through `cfg_attr`, or written
 * inside its item (`#![no_mangle]` in a function's body) counts too, and so does one whose name can't be read (see
 * linkingOf). Verus's trigger for a quantifier (quantifierTrigger) is none. `line` is the line of its item.
 */
function linkingAttributes(source) {
    return attributes(source.code).flatMap(attribute => {
        if (quantifierTrigger(source, attribute.start, attribute.inner))
            return [];
        const found = linkingOf(attribute.inner);
        if (found.how !== "applied" && found.how !== "conditional" && found.how !== "unread")
            return [];
        const name = found.how === "unread" ? plainAttribute(attribute.inner).replace(/\s+/g, " ").trim() : found.name;
        return [{ name, how: found.how, line: itemLine(source, lineOf(source.code, attribute.start)) }];
    });
}
/** The inline modules of masked Rust `code`, `mod <name> { … }`, each with where it starts, at its `pub` when it has one, and its braces. */
function inlineModules(code) {
    return [...code.matchAll(/(?<![A-Za-z0-9_])(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+(?:r#)?([A-Za-z_][A-Za-z0-9_]*)\s*\{/g)].map(match => {
        const open = match.index + match[0].length - 1;
        return { name: match[1], at: match.index, open, close: closingBracket(code, open) };
    });
}
/** The brace of masked Rust `code` that `at` sits directly inside, or -1 at the top; a `verus!` call's braces hold items as their module does, so they enclose nothing. */
function enclosingBrace(code, at) {
    let depth = 0;
    for (let back = at - 1; back >= 0; back--) {
        const char = code[back];
        if (char === "}")
            depth++;
        else if (char === "{") {
            if (depth > 0)
                depth--;
            else if (!/(?<![A-Za-z0-9_:])verus\s*!\s*$/.test(code.slice(Math.max(0, back - 32), back)))
                return back;
        }
    }
    return -1;
}
/** The attributes of masked Rust `code` written directly before offset `at`, nearest last. */
function attributesBefore(code, at) {
    const found = [];
    let cursor = at;
    for (const attribute of attributes(code).filter(entry => entry.end <= at).reverse()) {
        if (code.slice(attribute.end, cursor).trim() !== "")
            break;
        cursor = attribute.start;
        found.unshift(attribute);
    }
    return found;
}
/**
 * Whether one of an item's or a module's attributes can leave it out of the build or move it: any `cfg` but the
 * build-only `cfg(not(verus_keep_ghost))`, which the build always keeps, and any `cfg_attr`, whose payload, a `cfg`, a
 * `path` or a macro, can drop, move or rewrite the item even where its condition holds.
 */
const guarded = (inners) => inners.some(inner => {
    const plain = plainAttribute(inner);
    return /^\s*cfg_attr\s*\(/.test(plain) || (/^\s*cfg\s*\(/.test(plain) && !/^\s*cfg\s*\(\s*not\s*\(\s*verus_keep_ghost\s*\)\s*\)\s*$/.test(plain));
});
/** The `macro_rules!` bodies of masked Rust `code`, where a `mod` declares nothing until the macro is used. */
function macroBodies(code) {
    return [...code.matchAll(/\bmacro_rules\s*!\s*(?:r#)?[A-Za-z_][A-Za-z0-9_]*\s*[({[]/g)].map(match => {
        const open = match.index + match[0].length - 1;
        return { open, close: closingBracket(code, open) };
    });
}
const itemHead = /^(?:pub(?:\s*\([^)]*\))?\s+)?(?:(?:const|async|unsafe|safe|default)\s+|extern(?:\s+"[^"]*")?\s+)*(?:fn|static(?:\s+mut)?|const|struct|enum|union|trait|type|mod)\s+(?:r#)?([A-Za-z_][A-Za-z0-9_]*)/;
/**
 * Where a linking attribute of Rust `text` stands: the linking attribute's name, its `spelled` text with its arguments
 * (see attributeSpelling), so that one attribute matches only another with the same arguments, the item it is on (one written
 * after it, or for an inner one the function or module it is written in, from its `pub` or qualifiers on, so that the
 * attributes before it are read), the inline modules around that item,
 * outermost first, whether the attribute holds a macro's `$` (`unread`), whether it is in a `macro_rules!` body
 * (`inMacro`), a template no build applies until the macro is used, and whether the attribute, the item or one of those
 * modules is `guarded`. `item` is undefined when the item isn't one a module holds directly, by name: one in a
 * function's body or an impl, or none.
 */
/**
 * The attribute between `start` and `end` of Rust `text`, as one spelling compares it with another: its literals as they
 * are written, every other space and comment left out, and each raw identifier by its plain name. `code` is `text` with
 * comments and literals masked, and `literals` where they are.
 */
function attributeSpelling(text, code, literals, start, end) {
    let spelled = "";
    for (let at = start; at < end; at++) {
        if (literals.some(literal => literal.start <= at && at < literal.end))
            spelled += text[at];
        else if (code.startsWith("r#", at) && /[A-Za-z_]/.test(code[at + 2] ?? "") && !/[A-Za-z0-9_]/.test(code[at - 1] ?? ""))
            at++;
        else if (!/\s/.test(code[at]))
            spelled += code[at];
    }
    return spelled;
}
function linkingPlaces(text) {
    const { code, literals } = maskRust(text);
    const mods = inlineModules(code);
    const macros = macroBodies(code);
    return attributes(code).flatMap(attribute => {
        const plain = plainAttribute(attribute.inner);
        const name = firstLinkingName(plain);
        if (name === "")
            return [];
        let itemAt;
        let item;
        if (isInnerAttribute(code, attribute.start)) {
            const brace = enclosingBrace(code, attribute.start);
            const headStart = brace < 0 ? -1 : Math.max(code.lastIndexOf(";", brace), code.lastIndexOf("}", brace), code.lastIndexOf("{", brace - 1)) + 1;
            const head = brace < 0 ? undefined : [...code.slice(headStart, brace).matchAll(/(?<![A-Za-z0-9_])(?:pub(?:\s*\([^)]*\))?\s+)?(?:(?:const|async|unsafe|safe|default)\s+|extern(?:\s+"[^"]*")?\s+)*(?:fn|mod)\s+(?:r#)?([A-Za-z_][A-Za-z0-9_]*)/g)].at(-1);
            itemAt = head === undefined ? attribute.start : headStart + head.index;
            item = head?.[1];
        }
        else {
            itemAt = pastAttributes(code, attribute.end);
            item = itemHead.exec(code.slice(itemAt, itemAt + 400))?.[1];
        }
        const around = enclosingBrace(code, itemAt);
        const inside = mods.filter(mod => mod.open < itemAt && itemAt < mod.close).sort((a, b) => a.open - b.open);
        if (around >= 0 && !mods.some(mod => mod.open === around))
            item = undefined;
        const own = attributesBefore(code, itemAt).map(entry => entry.inner);
        return [{ name, at: attribute.start, spelled: attributeSpelling(text, code, literals, attribute.start, attribute.end).replace(/^#!?/, "#"), item, modules: inside.map(mod => mod.name), unread: plain.includes("$"), inMacro: macros.some(body => body.open < attribute.start && attribute.start < body.close), guarded: guarded([attribute.inner, ...own, ...inside.flatMap(mod => attributesBefore(code, mod.at).map(entry => entry.inner))]) }];
    });
}
/**
 * The module of each source file a crate builds, from its root file down the `mod <name>;` declarations rustc follows
 * (`<dir>/<name>.rs` or `<dir>/<name>/mod.rs`), and whether a declaration on the way can leave it out of the build. A
 * declaration with a `path` attribute, on it or on an inline module around it, isn't followed, since where rustc reads
 * it from isn't told here, and neither is one in a `macro_rules!` body, which declares nothing until the macro is used.
 */
function moduleFiles(sources, roots) {
    const real = (path) => realPathAsStored(path);
    const byPath = new Map(sources.map(source => [real(source.path), source]));
    const found = new Map();
    const queue = roots.filter(root => existsSync(root)).map(real).filter(root => byPath.has(root)).map(path => ({ path, modules: [], guarded: false, root: true }));
    while (queue.length) {
        const file = queue.shift();
        if (found.has(file.path))
            continue;
        found.set(file.path, { modules: file.modules, guarded: file.guarded });
        const source = byPath.get(file.path);
        const mods = inlineModules(source.code);
        const macros = macroBodies(source.code);
        const dir = file.root || basename(file.path) === "mod.rs" ? dirname(file.path) : join(dirname(file.path), basename(file.path, ".rs"));
        for (const declared of source.code.matchAll(/(?<![A-Za-z0-9_])(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+(?:r#)?([A-Za-z_][A-Za-z0-9_]*)\s*;/g)) {
            const at = declared.index;
            if (macros.some(body => body.open < at && at < body.close))
                continue;
            const own = attributesBefore(source.code, at).map(entry => entry.inner);
            const inside = mods.filter(mod => mod.open < at && at < mod.close).sort((a, b) => a.open - b.open);
            const routed = [...own, ...inside.flatMap(mod => attributesBefore(source.code, mod.at).map(entry => entry.inner))];
            if (routed.some(inner => /(?<![A-Za-z0-9_])path\s*=/.test(plainAttribute(inner))))
                continue;
            const folder = join(dir, ...inside.map(mod => mod.name));
            const modules = [...file.modules, ...inside.map(mod => mod.name), declared[1]];
            const isGuarded = file.guarded || guarded([...own, ...inside.flatMap(mod => attributesBefore(source.code, mod.at).map(entry => entry.inner))]);
            for (const candidate of [join(folder, `${declared[1]}.rs`), join(folder, declared[1], "mod.rs")]) {
                if (existsSync(candidate) && byPath.has(real(candidate)))
                    queue.push({ path: real(candidate), modules, guarded: isGuarded, root: false });
            }
        }
    }
    return found;
}
/**
 * The linking attributes of a glue binary's build that no TRUSTED linking attribute of its sources stands for, each as a
 * reason. `expanded` is the Rust text of the build's expansion, and `roots` its crate's root files. Each linking
 * attribute the build holds is matched, one to one, with a TRUSTED one of the sources by the attribute as it is spelled,
 * its arguments included (an `export_name` or a `link_section` names what it does), the modules around its item and the
 * item's name. A `macro_rules!` body is a template on both sides: the expansion keeps
 * the definition, and what each use wrote stands where the use is; a TRUSTED attribute in one stands for none, since
 * where and how often the macro is used isn't told here. One that a macro wrote, one on no item a module holds
 * directly, and one whose only match is a site that may be missing from the build or moved in it (see guarded) each
 * stands unmatched.
 */
function unmatchedLinking(expanded, sources, roots) {
    const files = moduleFiles(sources, roots);
    const listed = new Map();
    const guardedSites = new Map();
    for (const source of sources) {
        const file = files.get(realPathAsStored(source.path));
        if (file === undefined)
            continue;
        for (const place of linkingPlaces(source.text)) {
            if (place.item === undefined || place.unread || place.inMacro)
                continue;
            const line = itemLine(source, lineOf(source.code, place.at));
            if (!trustedBetween(source, blockTop(source, line), line).length)
                continue;
            const key = `${place.spelled} on ${[...file.modules, ...place.modules, place.item].join("::")}`;
            if (file.guarded || place.guarded)
                guardedSites.set(key, `${printedPath(source.path)}:${line}`);
            else
                listed.set(key, (listed.get(key) ?? 0) + 1);
        }
    }
    const reasons = [];
    for (const place of linkingPlaces(expanded)) {
        // A macro_rules! definition stays in the expansion; what each use of it wrote stands where the use is.
        if (place.inMacro)
            continue;
        if (place.item === undefined) {
            reasons.push(`${place.spelled} at line ${lineOf(expanded, place.at)} of what it builds stands on no item a module holds directly, so which TRUSTED attribute stands for it can't be told`);
            continue;
        }
        const key = `${place.spelled} on ${[...place.modules, place.item].join("::")}`;
        const left = listed.get(key) ?? 0;
        if (left > 0)
            listed.set(key, left - 1);
        else if (guardedSites.has(key))
            reasons.push(`${key}, whose TRUSTED attribute at ${guardedSites.get(key)} a cfg can leave out of the build, so it can't be told to be the one the build holds`);
        else
            reasons.push(`${key}, which no TRUSTED attribute of the sources is on (a macro may have written it: write it by hand, with its comment)`);
    }
    return reasons;
}
/** The folders whose files are never a project's own source: build output, version control, and installed packages. */
const notSource = new Set(["target", ".git", "node_modules", ".lake"]);
/**
 * Where `path` really is, named as its file system names it: every link followed, and each name as its folder holds it,
 * so every spelling of one file (in another case where names compare without case, or by Windows' 8.3 short name) gives
 * the same path; Node's realpathSync keeps the spelling it was given. Where the system's own lookup fails, Node's is
 * used, and a path neither resolves throws. It is contained.ts's realPathAsStored again, since the trust gate's Verus
 * part carries only the Verus modules.
 */
function realPathAsStored(path) {
    try {
        return realpathSync.native(path);
    }
    catch {
        return realpathSync(path);
    }
}
/**
 * The file in the project at `root` that a source file Verus or rustc names resolves to, tried beside the crate and
 * each folder above it up to `root`; or undefined, when it isn't there or isn't the project's own source: a path that
 * leads outside `root` (absolute, `..`, or through a symbolic link), or into build output, such as a build script's
 * OUT_DIR, or another folder `notSource` names.
 */
function resolveFile(file, crate, root) {
    if (!file)
        return undefined;
    // Each named as the file system stores it, so a spelling of the project's own file in another case, or by its 8.3
    // short name, is still inside it.
    const real = (path) => {
        try {
            return realPathAsStored(path);
        }
        catch {
            return undefined;
        }
    };
    const base = real(root) ?? resolve(root);
    const targets = [process.env.CARGO_TARGET_DIR].filter((dir) => !!dir).map(dir => real(dir) ?? resolve(dir));
    const own = (path) => {
        const at = real(path);
        if (at === undefined || !(at === base || at.startsWith(`${base}${sep}`)))
            return undefined;
        if (targets.some(dir => at === dir || at.startsWith(`${dir}${sep}`)))
            return undefined;
        return relative(base, at).split(sep).some(segment => notSource.has(segment)) ? undefined : path;
    };
    if (isAbsolute(file))
        return existsSync(file) ? own(file) : undefined;
    for (let at = resolve(crate);; at = resolve(at, "..")) {
        const candidate = join(at, file);
        if (existsSync(candidate))
            return own(candidate);
        if (at === resolve(root) || at === resolve(at, ".."))
            return undefined;
    }
}
/** The first line of `source` that holds code, which a file's leading comments sit above. */
const firstCodeLine = (source) => {
    const at = source.code.search(/\S/);
    return at < 0 ? 1 : lineOf(source.code, at);
};
function justify(items, sources, crate, root, files, buildScripts = [], resolved, logsRead = true) {
    const byPath = new Map(sources.map(source => [source.path, source]));
    const sites = [];
    const lines = [];
    /** The indexes in `lines` of the lines that count as missing or stray. */
    const refused = [];
    const refuse = (line) => {
        refused.push(lines.length);
        lines.push(line);
    };
    let missing = 0;
    const claimedByAssumptions = new Set();
    const add = (site) => {
        if (!sites.some(other => other.source === site.source && other.line === site.line && other.label === site.label && other.item === site.item))
            sites.push({ ...site, top: blockTop(site.source, site.line) });
    };
    const where = (source, line) => `${printedPath(relative(crate, source.path).split(sep).join("/"))}:${line}`;
    for (const item of items) {
        if (item.ignored)
            continue;
        // A trait impl Verus lists is placed by the impl the build compiles (account.ts), never by a name.
        if (item.trait !== undefined && item.id === "external")
            continue;
        if (item.id === "drop") {
            if (!resolved?.drops.has(item.path)) {
                missing++;
                refuse(`MISSING    drop ${friendlyName(item.path)}  (rustc finds a Drop impl for it that Verus ignores, and which impl the build compiles for it is unknown, so it can't be placed)`);
            }
            continue;
        }
        const path = resolveFile(item.file, crate, root);
        const source = path === undefined ? undefined : byPath.get(path);
        if (item.assumption) {
            missing++;
            if (source !== undefined)
                for (const comment of trustedBetween(source, blockTop(source, item.line), item.line))
                    claimedByAssumptions.add(comment);
            refuse(`ASSUMPTION ${item.id} ${friendlyName(item.path)}  ${source === undefined ? `${printedPath(item.file)}:${item.line}` : where(source, item.line)}  (an assume, an admit or an assume_termination is never trusted, whatever comment it has: prove it instead)`);
            continue;
        }
        if (source === undefined) {
            missing++;
            refuse(`MISSING    ${item.id} ${friendlyName(item.path)}  ${item.file ? `${printedPath(item.file)}:${item.line}` : "(no source location)"}  (${item.trait !== undefined && !item.file ? "Verus's impl names don't place this impl" : "it is placed outside this project's own sources, in build output, or in a file that can't be read"}, so its TRUSTED comment can't be checked)`);
            continue;
        }
        add({ label: `${item.id} ${friendlyName(item.path)}`, source, line: item.line, item: item.path });
    }
    for (const source of sources) {
        for (const attribute of attributes(source.code)) {
            if (/(?<![A-Za-z0-9_])automatically_derived(?![A-Za-z0-9_])/.test(plainAttribute(attribute.inner))) {
                missing++;
                refuse(`HAND-WRITTEN #[automatically_derived]  ${where(source, lineOf(source.code, attribute.start))}  (Verus reads an impl marked so as a derive's own and checks it differently, so only a derive may write it)`);
            }
            if (!/\bexternal_trait_specification\b/.test(attribute.inner))
                continue;
            const start = pastAttributes(source.code, attribute.end);
            const after = /^(?:pub(?:\s*\([^)]*\))?\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)/.exec(source.code.slice(start));
            const line = lineOf(source.code, after ? start + after[0].length - after[1].length : attribute.end);
            add({ label: `external_trait_specification ${after?.[1] ?? "?"}`, source, line, item: `external_trait_specification ${after?.[1] ?? "?"} ${line}` });
        }
        for (const found of linkingAttributes(source))
            add({ label: found.how === "unread" ? `#[${found.name}] on the item here, whose name pdd-kit can't read, so it may link or install the item outside Rust's names and change what verified code does at link or run time` : `#[${found.name}] on the item here, which links or installs it outside Rust's names and can change what verified code does at link or run time`, source, line: found.line, item: `linking ${found.name} ${found.line}` });
        for (const found of buildOnlyModules(source))
            add({ label: `unverified build-only code: mod ${found.name}, which only the build compiles`, source, line: found.line, item: `build-only mod ${found.name} ${found.line}` });
        for (const found of buildOnlyAttributes(source)) {
            if (found.refused !== undefined) {
                missing++;
                refuse(`REFUSED    #[cfg_attr(not(verus_keep_ghost), ${found.attribute})]  ${where(source, found.line)}  (${found.refused}: only a framework's macro on an item is taken on trust)`);
            }
            else
                add({ label: `the build applies #[${found.attribute}] to ${found.item}, which Verus doesn't see`, source, line: found.line, item: `build-only ${found.attribute} on ${found.item} ${found.line}`, names: found.names });
        }
    }
    for (const site of resolved?.sites ?? [])
        add({ label: site.label, source: site.source, line: site.line, item: site.item, tags: site.tags });
    for (const line of resolved?.missing ?? []) {
        missing++;
        refuse(line);
    }
    for (const script of buildScripts) {
        const source = byPath.get(script);
        if (source === undefined) {
            missing++;
            refuse(`MISSING    build script ${printedPath(relative(crate, script).split(sep).join("/"))}  (it can't be read, so its TRUSTED comment can't be checked)`);
        }
        else
            add({ label: `build script ${printedPath(relative(crate, script).split(sep).join("/"))}, which runs before every build and can change what it compiles`, source, line: firstCodeLine(source), item: script, always: true });
    }
    let elsewhere = 0;
    const mine = (site) => site.always === true || files === undefined || files.has(site.source.path) || [...files].some(file => file.endsWith(sep) && site.source.path.startsWith(file));
    // Each trusted item takes a TRUSTED line of its own from the comments above it, the nearest first, and each TRUSTED
    // line is one item's: a line no item takes is stray. Where several trait impls are written at one place (a derive's),
    // each takes the `// TRUSTED(<trait>): …` line that names its trait; a plain one serves an impl written alone.
    const used = new Set();
    const chosen = new Map();
    const ordered = sites.sort((a, b) => a.source.path.localeCompare(b.source.path) || a.line - b.line);
    const implsAt = (site) => new Set(ordered.filter(other => other.source === site.source && other.line === site.line && other.tags !== undefined).map(other => other.item)).size;
    for (const site of ordered) {
        const all = trustedBetween(site.source, site.top, site.line);
        const key = `${site.source.path}\0${site.line}\0${site.item}`;
        if (!chosen.has(key)) {
            const fits = (entry) => {
                const tag = trustedTag(entry);
                if (tag !== undefined)
                    return site.tags?.includes(tag) === true;
                return !(site.tags !== undefined && implsAt(site) > 1);
            };
            const comment = all.filter(entry => !used.has(entry) && fits(entry) && (site.names === undefined || site.names.every(name => mentions(entry.text, name)))).at(-1);
            if (comment !== undefined)
                used.add(comment);
            chosen.set(key, comment);
        }
        const comment = chosen.get(key);
        if (comment !== undefined)
            lines.push(`justified  ${site.label}  ${where(site.source, site.line)}  ${comment.text.trim()}`);
        else if (!mine(site)) {
            elsewhere++;
            lines.push(`note: no TRUSTED comment on ${site.label}  ${where(site.source, site.line)}, in a file this plan doesn't own`);
        }
        else {
            missing++;
            const sharing = new Set(ordered.filter(other => other.source === site.source && other.line === site.line && other.item !== site.item).map(other => other.item)).size;
            const why = site.tags !== undefined && implsAt(site) > 1 ? `${implsAt(site)} trusted impls are written here, and each needs a line of its own naming its trait: // TRUSTED(${site.tags[0]}): <why>`
                : sharing ? `${sharing} other trusted item(s) share this line, and each needs a TRUSTED line of its own: put each on its own line`
                    : site.names !== undefined && all.length ? `the TRUSTED comment above it doesn't name ${site.names.join(" and ")}, what it takes on trust`
                        : all.length ? "the TRUSTED comment above it is another trusted item's, and each needs its own"
                            : "no \"// TRUSTED: <why>\" in the comments directly above it";
            refuse(`MISSING    ${site.label}  ${where(site.source, site.line)}  (${why})`);
        }
    }
    let stray = 0;
    for (const source of sources) {
        for (const comment of source.comments) {
            if (!comment.lineComment || !trustedComment.test(comment.text.trim()) || used.has(comment) || claimedByAssumptions.has(comment))
                continue;
            if (files !== undefined && !files.has(source.path) && ![...files].some(file => file.endsWith(sep) && source.path.startsWith(file)))
                continue;
            if (!logsRead) {
                lines.push(`UNJUDGED   ${where(source, comment.line)}  "${comment.text.trim()}": a VIR log wasn't read, so what the verifier takes on trust here is unknown`);
                continue;
            }
            stray++;
            refuse(`STRAY      ${where(source, comment.line)}  "${comment.text.trim()}" sits on nothing the verifier takes on trust`);
        }
    }
    return { lines, missing, stray, elsewhere, refused };
}
return { readSource, blockTop, itemLine, traitImpls, pastAttributes, buildOnlyAttributes, listedBuildOnlyAttributes, buildOnlyModules, listedBuildOnlyModules, linkingAttributes, unmatchedLinking, realPathAsStored, resolveFile, justify };
})();

// expand-rules.ts
const module_backends_verus_expand_rules = (() => {
/**
 * The rules the Verus trust account compares a crate's two expansions by, and reads masked Rust by: which of the
 * verifier's items the build compiles too, which of the build's items the verifier lacks, which `use` glob-imports or
 * renames a module only the build compiles, the paths a `use` tree names, and where each item of masked code starts.
 * They are apart from the I/O around them so that they are proved with LemmaScript. The proofs read strings as Unicode
 * characters and Node reads them as UTF-16 code units. The rules compare a string only with ASCII text, at ASCII
 * characters, or with JavaScript's whitespace, all of which is one code unit, and they compare keys only whole. So on a
 * well-formed string the two readings give the same booleans, counts and returned text. An index counts characters in
 * the proofs and code units in Node, so after an astral character it differs: `itemHeads("\u{1F600};fn f")` is
 * `[2]` in Lean and `[3]` in Node, at the same `fn`. The tests check lone surrogates in Node.
 */
// The character classes are attribute-rules.ts's, written again here: lsc reads an imported function as an opaque
// one, whose answers no proof here could compute. The domain test checks that each copy answers as attribute-rules.ts's
// does on every UTF-16 code unit.
/** Whether `c` is an ASCII letter, digit or `_`, a character of an identifier's ASCII spelling. */
//@ pure
function isNameChar(c) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isNameChar(c)
    return (c >= "a" && c <= "z") || (c >= "A" && c <= "Z") || (c >= "0" && c <= "9") || c === "_";
}
/** Whether `c` is an ASCII letter or `_`, a character an identifier's ASCII spelling may start with. */
//@ pure
function isNameStart(c) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isNameStart(c)
    return (c >= "a" && c <= "z") || (c >= "A" && c <= "Z") || c === "_";
}
/** Whether `c` is a character JavaScript's `\s` matches. */
//@ pure
function isSpaceUnit(c) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isSpaceUnit(c)
    return c === " " || c === "\t" || c === "\n" || c === "\v" || c === "\f" || c === "\r" || c === "\u00a0" || c === "\u1680" ||
        (c >= "\u2000" && c <= "\u200a") || c === "\u2028" || c === "\u2029" || c === "\u202f" || c === "\u205f" || c === "\u3000" || c === "\ufeff";
}
/** How many of the first `n` of `keys` are `key`. */
//@ pure
function countIn(keys, key, n) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === countIn(keys, key, n)
    //@ type n nat
    //@ requires n <= keys.length
    //@ decreases n
    if (n === 0)
        return 0;
    return countIn(keys, key, n - 1) + (keys[n - 1] === key ? 1 : 0);
}
/**
 * Which of the verifier's items (`verifier`, their keys in order) the build compiles too: each is matched by one of the
 * build's items with its key (`plain`) while one is left, in order.
 */
function matchedInOrder(plain, verifier) {
    //@ type k nat
    //@ type i nat
    // A verifier item counts as the build's only while the build has more of its key than the verifier's items before it
    //@ ensures \result.length === verifier.length
    //@ ensures forall(i: nat, i < verifier.length ==> (\result[i] <==> countIn(verifier, verifier[i], i) < countIn(plain, verifier[i], plain.length)))
    const left = new Map();
    let k = 0;
    while (k < plain.length) {
        //@ invariant k <= plain.length
        //@ invariant forall(key: string, (left.has(key) ? left.get(key) : 0) === countIn(plain, key, k))
        //@ decreases plain.length - k
        const plainKey = plain[k];
        left.set(plainKey, (left.get(plainKey) ?? 0) + 1);
        k = k + 1;
    }
    const matched = [];
    let i = 0;
    while (i < verifier.length) {
        //@ invariant i <= verifier.length
        //@ invariant matched.length === i
        //@ invariant forall(key: string, (left.has(key) ? left.get(key) : 0) === Math.max(0, countIn(plain, key, plain.length) - countIn(verifier, key, i)))
        //@ invariant forall(j: nat, j < i ==> (matched[j] <==> countIn(verifier, verifier[j], j) < countIn(plain, verifier[j], plain.length)))
        //@ decreases verifier.length - i
        const verifierKey = verifier[i];
        const count = left.get(verifierKey) ?? 0;
        if (count > 0) {
            left.set(verifierKey, count - 1);
            matched.push(true);
        }
        else
            matched.push(false);
        i = i + 1;
    }
    return matched;
}
/**
 * How many times each of the build's items (`plain`, their keys in order) is compiled out under the verifier: at the
 * first item of each key, how many more items of that key the build has than the verifier (`verifier`), and at every
 * other item none.
 */
function compiledOutCounts(plain, verifier) {
    //@ type k nat
    //@ type i nat
    // Each key the build compiles is reported compiled out as many times as the build has more items of it than the verifier
    //@ ensures \result.length === plain.length
    //@ ensures forall(i: nat, i < plain.length ==> \result[i] === (countIn(plain, plain[i], i) === 0 ? Math.max(0, countIn(plain, plain[i], plain.length) - countIn(verifier, plain[i], verifier.length)) : 0))
    const left = new Map();
    let k = 0;
    while (k < plain.length) {
        //@ invariant k <= plain.length
        //@ invariant forall(key: string, (left.has(key) ? left.get(key) : 0) === countIn(plain, key, k))
        //@ decreases plain.length - k
        const plainKey = plain[k];
        left.set(plainKey, (left.get(plainKey) ?? 0) + 1);
        k = k + 1;
    }
    let i = 0;
    while (i < verifier.length) {
        //@ invariant i <= verifier.length
        //@ invariant forall(key: string, (left.has(key) ? left.get(key) : 0) === Math.max(0, countIn(plain, key, plain.length) - countIn(verifier, key, i)))
        //@ decreases verifier.length - i
        const verifierKey = verifier[i];
        const count = left.get(verifierKey) ?? 0;
        if (count > 0)
            left.set(verifierKey, count - 1);
        i = i + 1;
    }
    const counts = [];
    const reported = new Set();
    k = 0;
    while (k < plain.length) {
        //@ invariant k <= plain.length
        //@ invariant counts.length === k
        //@ invariant forall(key: string, reported.has(key) <==> countIn(plain, key, k) > 0)
        //@ invariant forall(key: string, (left.has(key) ? left.get(key) : 0) === Math.max(0, countIn(plain, key, plain.length) - countIn(verifier, key, verifier.length)))
        //@ invariant forall(j: nat, j < k ==> counts[j] === (countIn(plain, plain[j], j) === 0 ? Math.max(0, countIn(plain, plain[j], plain.length) - countIn(verifier, plain[j], verifier.length)) : 0))
        //@ decreases plain.length - k
        const key = plain[k];
        if (reported.has(key))
            counts.push(0);
        else {
            reported.add(key);
            counts.push(left.get(key) ?? 0);
        }
        k = k + 1;
    }
    return counts;
}
/** Where the run of identifier characters (`A`–`Z`, `a`–`z`, `0`–`9`, `_`) that starts at `i` of `text` ends. */
//@ pure
function wordRunEnd(text, i) {
    //@ type \result nat
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === wordRunEnd(text, i)
    //@ type i nat
    //@ decreases text.length - i
    if (i >= text.length || !isNameChar(text.slice(i, i + 1)))
        return i;
    return wordRunEnd(text, i + 1);
}
/** Where the run of identifier characters that starts at `i` of `text` ends, as wordRunEnd reads it, in a loop. */
function wordRunEndOf(text, i) {
    //@ type \result nat
    //@ type i nat
    //@ type at nat
    //@ type answer nat
    // Note: the reading that runs.
    //@ ensures \result === wordRunEnd(text, i)
    let at = i;
    let done = false;
    let answer = i;
    while (at < text.length && !done) {
        //@ invariant !done ==> wordRunEnd(text, at) === wordRunEnd(text, i)
        //@ invariant done ==> answer === wordRunEnd(text, i)
        //@ decreases text.length - at
        if (isNameChar(text.slice(at, at + 1)))
            at = at + 1;
        else {
            answer = at;
            done = true;
            at = text.length;
        }
    }
    if (!done)
        answer = at;
    return answer;
}
/**
 * Whether the module `name` is glob-imported (`name::*`) or renamed (`name as x`, where `x` isn't a path) at `j` of
 * `use`, a `use` item's text, as `(?<![A-Za-z0-9_])name::\*|(?<![A-Za-z0-9_])name as (?![A-Za-z0-9_]*::)` finds it.
 */
//@ pure
function globOrRenameAt(use, j, name) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === globOrRenameAt(use, j, name)
    //@ type j nat
    const nameEnd = j + name.length;
    const after = wordRunEnd(use, nameEnd + 4);
    const named = use.slice(j, nameEnd) === name && !(j > 0 && isNameChar(use.slice(j - 1, j)));
    return named && (use.slice(nameEnd, nameEnd + 3) === "::*" || (use.slice(nameEnd, nameEnd + 4) === " as " && use.slice(after, after + 2) !== "::"));
}
/** Whether `use`, a `use` item's text, glob-imports or renames `name` anywhere, as globOrRenameAt reads it. */
function globsOrRenames(use, name) {
    //@ type j nat
    // A use globs or renames a name exactly when, after no word character, the name is followed by ::* or by ' as ' and no path
    //@ ensures \result <==> exists(j: nat, j < use.length && globOrRenameAt(use, j, name))
    let found = false;
    let j = 0;
    while (j < use.length && !found) {
        //@ invariant j <= use.length
        //@ invariant found <==> exists(k: nat, k < j && globOrRenameAt(use, k, name))
        //@ decreases use.length - j
        const nameEnd = j + name.length;
        if (use.slice(j, nameEnd) === name && !(j > 0 && isNameChar(use.slice(j - 1, j)))) {
            if (use.slice(nameEnd, nameEnd + 3) === "::*")
                found = true;
            else if (use.slice(nameEnd, nameEnd + 4) === " as ") {
                // The identifier after `as` is read only where the name and ` as ` stand, so each is read once.
                const after = wordRunEndOf(use, nameEnd + 4);
                if (use.slice(after, after + 2) !== "::")
                    found = true;
            }
        }
        j = j + 1;
    }
    return found;
}
/** `text` without one `::` at its end. */
//@ pure
function withoutTrailingColons(text) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === withoutTrailingColons(text)
    if (text.length >= 2 && text.slice(text.length - 2, text.length) === "::")
        return text.slice(0, text.length - 2);
    return text;
}
/**
 * How many paths the use tree `tree` names from `i` on, `depth` braces deep, with `segment` the name read so far: one
 * for each name that ends at a `,`, at a `}` or at the tree's end, where a `}` with no brace open ends the tree.
 */
//@ pure
function leavesFrom(tree, i, depth, segment) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === leavesFrom(tree, i, depth, segment)
    //@ type i nat
    //@ type depth nat
    //@ type \result nat
    //@ decreases tree.length - i
    const named = segment === "" ? 0 : 1;
    if (i >= tree.length)
        return named;
    const c = tree.slice(i, i + 1);
    if (c === "{")
        return leavesFrom(tree, i + 1, depth + 1, "");
    if (c === ",")
        return named + leavesFrom(tree, i + 1, depth, "");
    if (c === "}")
        return depth === 0 ? named : named + leavesFrom(tree, i + 1, depth - 1, "");
    return leavesFrom(tree, i + 1, depth, segment + c);
}
/**
 * The paths the use tree `tree` names from `i` on, as useTreePaths reads it: `prefixes` holds the path each open brace
 * starts its names with, the last one innermost, and `segment` the name read so far.
 */
//@ pure
function pathsFrom(tree, i, prefixes, segment) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === pathsFrom(tree, i, prefixes, segment)
    //@ type i nat
    //@ requires prefixes.length >= 1
    //@ decreases tree.length - i
    const top = prefixes[prefixes.length - 1];
    if (i >= tree.length)
        return segment === "" ? [] : [top + segment];
    const c = tree.slice(i, i + 1);
    if (c === "{") {
        const base = withoutTrailingColons(top + segment);
        return pathsFrom(tree, i + 1, prefixes.concat([base === "" ? "" : base + "::"]), "");
    }
    if (c === "," || c === "}") {
        const named = segment === "" ? [] : [segment === "self" ? withoutTrailingColons(top) : top + segment];
        if (c === ",")
            return named.concat(pathsFrom(tree, i + 1, prefixes, ""));
        if (prefixes.length === 1)
            return named;
        return named.concat(pathsFrom(tree, i + 1, prefixes.slice(0, prefixes.length - 1), ""));
    }
    return pathsFrom(tree, i + 1, prefixes, segment + c);
}
/** Whether `text` holds a brace or a comma, so that it is more than one path. */
//@ pure
function holdsBraceOrComma(text) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === holdsBraceOrComma(text)
    return text.indexOf("{") >= 0 || text.indexOf("}") >= 0 || text.indexOf(",") >= 0;
}
/**
 * The paths a use tree, its spaces removed, names: `a::{b,c::d}` is `a::b` and `a::c::d`, and `a::{self,b}` is `a` and
 * `a::b`. A `}` with no brace open ends the tree.
 */
function useTreePaths(tree) {
    //@ type i nat
    // A use tree yields one path for each name it ends at a comma, a closing brace or its end
    //@ ensures \result.length === leavesFrom(tree, 0, 0, "")
    // Note: each path is one path, never a tree.
    //@ ensures forall(p: nat, p < \result.length ==> !holdsBraceOrComma(\result[p]))
    // Note: the reading that runs.
    //@ ensures \result === pathsFrom(tree, 0, [""], "")
    const paths = [];
    const prefixes = [""];
    let segment = "";
    let stopped = false;
    let i = 0;
    while (i < tree.length && !stopped) {
        //@ invariant prefixes.length >= 1
        //@ invariant !stopped ==> paths.concat(pathsFrom(tree, i, prefixes, segment)) === pathsFrom(tree, 0, [""], "")
        //@ invariant stopped ==> paths === pathsFrom(tree, 0, [""], "")
        //@ decreases tree.length - i
        const c = tree.slice(i, i + 1);
        const top = prefixes[prefixes.length - 1];
        if (c === "{") {
            const base = withoutTrailingColons(top + segment);
            prefixes.push(base === "" ? "" : base + "::");
            segment = "";
        }
        else if (c === "," || c === "}") {
            if (segment !== "")
                paths.push(segment === "self" ? withoutTrailingColons(top) : top + segment);
            segment = "";
            if (c === "}") {
                if (prefixes.length === 1)
                    stopped = true;
                else
                    prefixes.pop();
            }
        }
        else
            segment = segment + c;
        i = i + 1;
    }
    if (!stopped && segment !== "" && prefixes.length > 0)
        paths.push(prefixes[prefixes.length - 1] + segment);
    return paths;
}
/** The last character of `code` before `at` that isn't a space, or "" when there is none. */
//@ pure
function lastNonSpaceBefore(code, at) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === lastNonSpaceBefore(code, at)
    //@ type at nat
    //@ decreases at
    if (at === 0)
        return "";
    const c = code.slice(at - 1, at);
    if (isSpaceUnit(c))
        return lastNonSpaceBefore(code, at - 1);
    return c;
}
/** Whether `at` of masked Rust `code` is an item's place: the code's start, or after a `;`, a brace or an attribute's `]`. */
//@ pure
function itemPlace(code, at) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === itemPlace(code, at)
    //@ type at nat
    const last = lastNonSpaceBefore(code, at);
    return last === "" || last === ";" || last === "{" || last === "}" || last === "]";
}
/** Whether `at` of `code` is an item's place, as itemPlace reads it, looking back over the spaces before it in a loop. */
function itemPlaceOf(code, at) {
    //@ type at nat
    //@ type back nat
    // Note: the reading that runs.
    //@ ensures \result === itemPlace(code, at)
    let back = at;
    let last = "";
    while (back > 0) {
        //@ invariant last === "" ==> lastNonSpaceBefore(code, back) === lastNonSpaceBefore(code, at)
        //@ invariant last !== "" ==> last === lastNonSpaceBefore(code, at)
        //@ invariant last !== "" ==> back === 0
        //@ decreases back
        const c = code.slice(back - 1, back);
        if (isSpaceUnit(c))
            back = back - 1;
        else {
            last = c;
            back = 0;
        }
    }
    return last === "" || last === ";" || last === "{" || last === "}" || last === "]";
}
/** Whether `word` is the keyword of an item: `fn`, `struct`, `enum`, `union`, `trait`, `impl`, `mod`, `static`, `type` or `const`. */
//@ pure
function isItemKeyword(word) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isItemKeyword(word)
    return word === "fn" || word === "struct" || word === "enum" || word === "union" || word === "trait" || word === "impl" ||
        word === "mod" || word === "static" || word === "type" || word === "const";
}
/** Whether `word` may qualify an item before its keyword: `const`, `async`, `unsafe`, `default`, `extern` or `auto`. */
//@ pure
function isItemQualifier(word) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === isItemQualifier(word)
    return word === "const" || word === "async" || word === "unsafe" || word === "default" || word === "extern" || word === "auto";
}
/** Where the spaces at `at` of `code` end: the first index from `at` that isn't a space, or the code's end. */
//@ pure
function spacesFrom(code, at) {
    //@ type \result nat
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === spacesFrom(code, at)
    //@ type at nat
    //@ decreases code.length - at
    if (at < code.length && isSpaceUnit(code.slice(at, at + 1)))
        return spacesFrom(code, at + 1);
    return at;
}
/** Where the spaces at `at` of `code` end, as spacesFrom reads it, in a loop. */
function spacesEnd(code, at) {
    //@ type \result nat
    //@ type at nat
    //@ type stop nat
    //@ type answer nat
    // Note: the reading that runs.
    //@ ensures \result === spacesFrom(code, at)
    let stop = at;
    let done = false;
    let answer = at;
    while (stop < code.length && !done) {
        //@ invariant !done ==> spacesFrom(code, stop) === spacesFrom(code, at)
        //@ invariant done ==> answer === spacesFrom(code, at)
        //@ decreases code.length - stop
        if (isSpaceUnit(code.slice(stop, stop + 1)))
            stop = stop + 1;
        else {
            answer = stop;
            done = true;
            stop = code.length;
        }
    }
    if (!done)
        answer = stop;
    return answer;
}
/** Where the first `)` of `code` from `at` is, or the code's end when there is none. */
//@ pure
function closeParenAt(code, at) {
    //@ type \result nat
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === closeParenAt(code, at)
    //@ type at nat
    //@ decreases code.length - at
    if (at >= code.length)
        return code.length;
    if (code.slice(at, at + 1) === ")")
        return at;
    return closeParenAt(code, at + 1);
}
/** Where the first `)` of `code` from `at` is, or the code's end when there is none, as closeParenAt reads it, in a loop. */
function closeParenFrom(code, at) {
    //@ type \result nat
    //@ type at nat
    //@ type stop nat
    // Note: the reading that runs.
    //@ ensures \result === closeParenAt(code, at)
    let stop = at;
    while (stop < code.length && code.slice(stop, stop + 1) !== ")") {
        //@ invariant at <= stop
        //@ invariant closeParenAt(code, stop) === closeParenAt(code, at)
        //@ decreases code.length - stop
        stop = stop + 1;
    }
    return stop < code.length ? stop : code.length;
}
/**
 * Where the qualifiers of an item's head that continue at `read` of `code` end: past each qualifier and the spaces after
 * it, but a `const` that no qualifier or item keyword follows is the item's keyword.
 */
//@ pure
function qualifiedFrom(code, read) {
    //@ type \result nat
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === qualifiedFrom(code, read)
    //@ type read nat
    //@ decreases code.length - read
    const current = code.slice(read, wordRunEnd(code, read));
    if (read >= code.length)
        return read;
    if (!isItemQualifier(current))
        return read;
    const after = spacesFrom(code, wordRunEnd(code, read));
    if (after <= read)
        return read;
    const following = code.slice(after, wordRunEnd(code, after));
    if (current === "const" && !isItemQualifier(following) && !isItemKeyword(following))
        return read;
    return qualifiedFrom(code, after);
}
/** Where the qualifiers of an item's head that continue at `read` end, as qualifiedFrom reads it, in a loop. */
function qualifiedEnd(code, read) {
    //@ type \result nat
    //@ type read nat
    //@ type at nat
    //@ type answer nat
    // Note: the reading that runs.
    //@ ensures \result === qualifiedFrom(code, read)
    let at = read;
    let done = false;
    let answer = read;
    while (at < code.length && !done) {
        //@ invariant !done ==> qualifiedFrom(code, at) === qualifiedFrom(code, read)
        //@ invariant done ==> answer === qualifiedFrom(code, read)
        //@ decreases code.length - at
        const current = code.slice(at, wordRunEndOf(code, at));
        const after = spacesEnd(code, wordRunEndOf(code, at));
        const following = code.slice(after, wordRunEndOf(code, after));
        if (!isItemQualifier(current) || after <= at || (current === "const" && !isItemQualifier(following) && !isItemKeyword(following))) {
            answer = at;
            done = true;
            at = code.length;
        }
        else
            at = after;
    }
    if (!done)
        answer = at;
    return answer;
}
/** Where the read of an item's head that starts at `start` of `code` stops: past `pub` or `pub(…)`, and the qualifiers. */
//@ pure
function headRead(code, start) {
    //@ type \result nat
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === headRead(code, start)
    //@ type start nat
    if (code.slice(start, wordRunEnd(code, start)) !== "pub")
        return qualifiedFrom(code, start);
    const read = spacesFrom(code, start + 3);
    if (code.slice(read, read + 1) !== "(")
        return qualifiedFrom(code, read);
    const close = closeParenAt(code, read);
    return qualifiedFrom(code, close >= code.length ? code.length : spacesFrom(code, close + 1));
}
/** Where the read of an item's head that starts at `start` stops, as headRead reads it, with loops. */
function headReadOf(code, start) {
    //@ type \result nat
    //@ type start nat
    // Note: the reading that runs.
    //@ ensures \result === headRead(code, start)
    if (code.slice(start, wordRunEndOf(code, start)) !== "pub")
        return qualifiedEnd(code, start);
    const read = spacesEnd(code, start + 3);
    if (code.slice(read, read + 1) !== "(")
        return qualifiedEnd(code, read);
    const close = closeParenFrom(code, read);
    return qualifiedEnd(code, close >= code.length ? code.length : spacesEnd(code, close + 1));
}
/** Where a macro's path that continues at `after` of `code` ends: past each `::` and the identifier after it. */
//@ pure
function macroPathEnd(code, after) {
    //@ type \result nat
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === macroPathEnd(code, after)
    //@ type after nat
    //@ decreases code.length - after
    if (after >= code.length)
        return after;
    if (code.slice(after, after + 2) !== "::" || !isNameStart(code.slice(after + 2, after + 3)))
        return after;
    const next = wordRunEnd(code, after + 2);
    if (next <= after)
        return after;
    return macroPathEnd(code, next);
}
/** Where a macro's path that continues at `after` ends, as macroPathEnd reads it, in a loop. */
function macroPathEndOf(code, after) {
    //@ type \result nat
    //@ type after nat
    //@ type at nat
    //@ type answer nat
    // Note: the reading that runs.
    //@ ensures \result === macroPathEnd(code, after)
    let at = after;
    let done = false;
    let answer = after;
    while (at < code.length && !done) {
        //@ invariant !done ==> macroPathEnd(code, at) === macroPathEnd(code, after)
        //@ invariant done ==> answer === macroPathEnd(code, after)
        //@ decreases code.length - at
        const pathed = code.slice(at, at + 2) === "::" && isNameStart(code.slice(at + 2, at + 3));
        const next = wordRunEndOf(code, at + 2);
        if (!pathed || next <= at) {
            answer = at;
            done = true;
            at = code.length;
        }
        else
            at = next;
    }
    if (!done)
        answer = at;
    return answer;
}
/**
 * Whether an item's head starts at `start` of masked Rust `code`: once past its visibility and qualifiers, an item's
 * keyword, or, when there are none, a macro call's path and `!` (but `verus!`'s).
 */
//@ pure
function headAt(code, start) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === headAt(code, start)
    //@ type start nat
    const token = code.slice(start, wordRunEnd(code, start));
    const read = headRead(code, start);
    const current = code.slice(read, wordRunEnd(code, read));
    if (isItemKeyword(current))
        return true;
    if (current !== token || current === "" || current === "verus")
        return false;
    const bang = spacesFrom(code, macroPathEnd(code, read + current.length));
    return code.slice(bang, bang + 1) === "!";
}
/** Whether an item's head starts at `start`, as headAt reads it, with loops, given where its read stops (`read`). */
function headAtOf(code, start, read) {
    //@ type start nat
    //@ type read nat
    //@ requires read === headRead(code, start)
    // Note: the reading that runs.
    //@ ensures \result === headAt(code, start)
    const token = code.slice(start, wordRunEndOf(code, start));
    const current = code.slice(read, wordRunEndOf(code, read));
    if (isItemKeyword(current))
        return true;
    if (current !== token || current === "" || current === "verus")
        return false;
    const bang = spacesEnd(code, macroPathEndOf(code, read + current.length));
    return code.slice(bang, bang + 1) === "!";
}
/** The later of two offsets. */
//@ pure
function later(a, b) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === later(a, b)
    //@ type a nat
    //@ type b nat
    //@ type \result nat
    return a > b ? a : b;
}
/** The heads of masked Rust `code` from `at` on, as itemHeads reads them: see itemHeads. */
//@ pure
function headsFrom(code, at) {
    // Note: a call is the rule itself, which the proofs that call it rely on.
    //@ ensures \result === headsFrom(code, at)
    //@ type at nat
    //@ decreases code.length - at
    if (at >= code.length)
        return [];
    const c = code.slice(at, at + 1);
    if (isSpaceUnit(c) || !isNameStart(c))
        return headsFrom(code, at + 1);
    const tokenEnd = wordRunEnd(code, at);
    if (tokenEnd <= at)
        return headsFrom(code, at + 1);
    if (!itemPlace(code, at))
        return headsFrom(code, tokenEnd);
    const next = later(wordRunEnd(code, headRead(code, at)), wordRunEnd(code, at));
    if (next <= at)
        return headsFrom(code, at + 1);
    if (headAt(code, at))
        return [at].concat(headsFrom(code, next));
    return headsFrom(code, next);
}
/**
 * Where each item of masked Rust `code` starts that sits at an item's place (the start, or after a `;`, a brace or an
 * attribute's `]`): a `fn`, `struct`, `enum`, `union`, `trait`, `impl`, `mod`, `static`, `type` or `const`, after its
 * visibility and qualifiers, and a macro call (but `verus!`'s), read in one pass token by token, so the time it takes
 * grows with the code's length alone. Literals and comments are spaces in masked code, so `extern "C"` reads as
 * `extern`.
 */
function itemHeads(code) {
    //@ type at nat
    // Every head it reports starts an identifier at an item's place, each after the one before it
    //@ ensures forall(p: nat, p < \result.length ==> \result[p] < code.length && isNameStart(code.slice(\result[p], \result[p] + 1)) && itemPlace(code, \result[p]))
    //@ ensures forall(p: nat, p + 1 < \result.length ==> \result[p] < \result[p + 1])
    // Note: the reading that runs.
    //@ ensures \result === headsFrom(code, 0)
    const heads = [];
    let at = 0;
    while (at < code.length) {
        //@ invariant heads.concat(headsFrom(code, at)) === headsFrom(code, 0)
        //@ decreases code.length - at
        const c = code.slice(at, at + 1);
        if (isSpaceUnit(c) || !isNameStart(c))
            at = at + 1;
        else {
            const tokenEnd = wordRunEndOf(code, at);
            if (tokenEnd <= at)
                at = at + 1;
            else if (!itemPlaceOf(code, at))
                at = tokenEnd;
            else {
                const read = headReadOf(code, at);
                const next = later(wordRunEndOf(code, read), tokenEnd);
                if (next <= at)
                    at = at + 1;
                else {
                    if (headAtOf(code, at, read))
                        heads.push(at);
                    at = next;
                }
            }
        }
    }
    return heads;
}
// pdd_spot: the verifier's second item of a key the build has once isn't the build's, nor is a key the build lacks.
//@ ensures \result.length === 5
//@ ensures \result[0]
//@ ensures !\result[1]
//@ ensures \result[2]
//@ ensures !\result[3]
//@ ensures \result[4]
function spotMatchedInOrder() {
    return matchedInOrder(["a", "b", "d"], ["a", "a", "b", "c", "d"]);
}
// pdd_spot: a key the build has twice and the verifier once is compiled out once, at its first item, and keys only the build has as often as it has them.
//@ ensures \result.length === 5
//@ ensures \result[0] === 1
//@ ensures \result[1] === 0
//@ ensures \result[2] === 2
//@ ensures \result[3] === 0
//@ ensures \result[4] === 1
function spotCompiledOutCounts() {
    return compiledOutCounts(["a", "a", "b", "b", "c"], ["a"]);
}
// pdd_spot: a key the verifier has more of than the build is compiled out no times.
//@ ensures \result.length === 2
//@ ensures \result[0] === 0
//@ ensures \result[1] === 1
function spotVerifierSurplusZero() {
    return compiledOutCounts(["a", "b"], ["a", "a"]);
}
// pdd_spot: a use that glob-imports a build-only module is refused.
//@ ensures \result === true
function spotGlobImported() {
    return globsOrRenames("use crate::routes::*;", "routes");
}
// pdd_spot: a use that renames a build-only module is refused.
//@ ensures \result === true
function spotRenamed() {
    return globsOrRenames("use crate::routes as r;", "routes");
}
// pdd_spot: a module whose name only ends with the build-only module's is no glob of it.
//@ ensures \result === false
function spotLongerNameKept() {
    return globsOrRenames("use crate::myroutes::*;", "routes");
}
// pdd_spot: `as` followed by a path isn't a rename the account reads.
//@ ensures \result === false
function spotRenamedPathKept() {
    return globsOrRenames("use crate::routes as r::x;", "routes");
}
// pdd_spot: a nested use tree names each path in full, `self` as the path it is in.
//@ ensures \result.length === 3
//@ ensures \result[0] === "a::b"
//@ ensures \result[1] === "a::c::d"
//@ ensures \result[2] === "a::c"
function spotUseTreePaths() {
    return useTreePaths("a::{b,c::{d,self}}");
}
// pdd_spot: a `}` with no brace open ends the use tree.
//@ ensures \result.length === 1
//@ ensures \result[0] === "a"
function spotUseTreeEnds() {
    return useTreePaths("a}b");
}
// pdd_spot: an item's head is found past its visibility and qualifiers, and verus!'s call is no item.
//@ ensures \result.length === 2
//@ ensures \result[0] === 0
//@ ensures \result[1] === 27
function spotItemHeads() {
    return itemHeads("pub(crate) unsafe fn f(){} x!(); verus!{}");
}
// pdd_spot: a macro called by a qualified path is an item's head.
//@ ensures \result.length === 1
//@ ensures \result[0] === 2
function spotQualifiedMacroHead() {
    return itemHeads("; a::b!{}");
}
// pdd_spot: a const no qualifier or keyword follows is the item's own keyword.
//@ ensures \result.length === 1
//@ ensures \result[0] === 2
function spotConstItem() {
    return itemHeads("; const X: u8 = 1;");
}
// pdd_spot: a keyword after a word is at no item's place.
//@ ensures \result.length === 0
function spotNotAtPlace() {
    return itemHeads("x fn f");
}
return { isNameChar, isNameStart, isSpaceUnit, countIn, matchedInOrder, compiledOutCounts, wordRunEnd, wordRunEndOf, globOrRenameAt, globsOrRenames, withoutTrailingColons, leavesFrom, pathsFrom, holdsBraceOrComma, useTreePaths, lastNonSpaceBefore, itemPlace, itemPlaceOf, isItemKeyword, isItemQualifier, spacesFrom, spacesEnd, closeParenAt, closeParenFrom, qualifiedFrom, qualifiedEnd, headRead, headReadOf, macroPathEnd, macroPathEndOf, headAt, headAtOf, later, headsFrom, itemHeads, spotMatchedInOrder, spotCompiledOutCounts, spotVerifierSurplusZero, spotGlobImported, spotRenamed, spotLongerNameKept, spotRenamedPathKept, spotUseTreePaths, spotUseTreeEnds, spotItemHeads, spotQualifiedMacroHead, spotConstItem, spotNotAtPlace };
})();

// expand.ts
const module_backends_verus_expand = (() => {
const { readFile } = node_fs_promises;
const { mentions } = module_backends_verus_attribute_rules;
const { compiledOutCounts, globsOrRenames, itemHeads, matchedInOrder, useTreePaths } = module_backends_verus_expand_rules;
const { closingBracket } = module_backends_verus_rust_text_rules;
const { attributes, maskRust, wordEndingAt } = module_backends_verus_rusttext;
const { rustName } = module_backends_verus_vir;
const { printedPath } = module_workflows_lib_printed_path;
/**
 * Whether the verifier compiles what the build compiles. The crate is expanded twice with rustc's own
 * `-Zunpretty=expanded`: once as a plain build (`cargo rustc`), and once by Verus itself (`cargo verus verify -- -Zunpretty=expanded`),
 * whose second pass is the crate with Verus's cfgs, its build scripts and macros, and the ghost code erased. rustc does
 * the cfg evaluation, the macro expansion, `#[path]` and `include!`, so no spelling of a cfg, no macro, no file outside a
 * scan and no build script that looks for the verifier can hide a difference. The two must hold the same items, Verus's
 * own attributes aside: what may differ is only what the crate compiles for the verifier alone, its ghost items (spec and
 * proof functions, specs of outside code), the `use` items of the spec module or of vstd, and the spec module itself,
 * which must hold nothing that runs.
 */
/** The attributes Verus writes or reads on an item, which a plain build doesn't have or ignores: `#[verus::…]`, `#[verifier::…]`, `#[verifier(…)]`. */
const verusAttribute = /^#\s*\[\s*(?:verus\s*::|verifier\s*(?:::|\())/;
/**
 * What marks an item as ghost in Verus's expansion: a spec or proof function, by the mark `verus!` writes or the mode
 * attribute Verus also reads (`#[verifier::spec]`, which macros such as a state machine's write), or a spec of outside
 * code.
 */
const ghostMarker = /#\s*\[\s*verus\s*::\s*internal\s*\(\s*(?:spec|proof|external_fn_specification|external_trait_specification|broadcast_forall)\b|#\s*\[\s*verifier\s*::\s*external_(?:type|trait|fn)_specification\b|#\s*\[\s*verifier\s*(?:::\s*(?:spec|proof)\b|\(\s*(?:spec|proof)\b)/;
/** The marker Verus's `#[derive(Structural)]` puts on the const block it writes. */
const structuralWrapper = /#\s*\[\s*verus\s*::\s*internal\s*\(\s*structural_const_wrapper\s*\)\s*\]/;
/** The head of an impl of vstd's `Structural` marker, as that derive writes it. */
const structuralImpl = /^unsafe impl(?:<[^{]*?>)? ?(?:::)?(?:vstd::prelude|verus_builtin)::Structural for\b/;
/** The one function such an impl holds: a check, at compile time, that each field's type is Structural. */
const structuralCheck = /^(?:#\[(?:inline|doc\(hidden\))\] )*fn assert_receiver_is_structural\(&self\) -> \(\) \{(?:let _: [^;{}]*; ?)*\}$/;
/** The body Verus's erased pass leaves a proof or spec function it erases whole: a call to panic, its signature gone. */
const erasedStub = /^\{\s*::core::panicking::panic\("not implemented"\)\s*\}$/;
/**
 * `text` with its comments blanked (`clean`), and also with every attribute of Verus's own blanked, wherever it is
 * (`keyed`): rustc ignores those, and Verus writes some inside bodies (`#[verifier::invariant_block]`), so they are no
 * difference between what the verifier checks and what ships.
 */
function prepare(text, mask) {
    const plain = text.split("");
    for (const comment of mask.comments)
        for (let at = comment.start; at < comment.end; at++)
            if (plain[at] !== "\n")
                plain[at] = " ";
    const clean = plain.join("");
    for (const attribute of attributes(mask.code)) {
        if (!verusAttribute.test(mask.code.slice(attribute.start, attribute.end).replace(/^#\s*!/, "#")))
            continue;
        for (let at = attribute.start; at < attribute.end; at++)
            if (plain[at] !== "\n")
                plain[at] = " ";
    }
    const literal = new Uint8Array(text.length);
    for (const span of mask.literals)
        literal.fill(1, span.start, span.end);
    return { clean, keyed: plain.join(""), literal };
}
/**
 * The text of `ranges` of `prepared.keyed` as an item's key, each literal kept as it is written: spaces collapsed where
 * both pretty printers put them alike (none inside brackets' edges, one elsewhere), a trailing comma before `}` or `]`
 * dropped, and each empty block that stands as a statement dropped, which is what Verus's erased pass leaves of a
 * `proof { … }` block a plain build drops whole.
 */
function keyOf(prepared, ranges) {
    const literals = [];
    const code = ranges.map(([from, to]) => {
        let out = "";
        for (let at = from; at < to;) {
            let end = at;
            const inLiteral = prepared.literal[at] === 1;
            while (end < to && (prepared.literal[end] === 1) === inLiteral)
                end++;
            if (inLiteral) {
                literals.push(prepared.keyed.slice(at, end));
                out += `\u0001${literals.length - 1}\u0001`;
            }
            else
                out += prepared.keyed.slice(at, end);
            at = end;
        }
        return out;
    }).join(" ");
    // A trailing comma before `}` or `]` is optional and printed either way; before `)` it makes a one-element tuple.
    let key = code.replace(/\s+/g, " ").replace(/([({[]) /g, "$1").replace(/ ([)}\]])/g, "$1").replace(/,([}\]])/g, "$1");
    for (let before = ""; before !== key;) {
        before = key;
        key = key.replace(/([{;}]) ?\{\} ?;?/g, "$1");
    }
    return key.trim().replace(/\u0001(\d+)\u0001/g, (_, index) => literals[Number(index)]);
}
/**
 * The items of expanded Rust `text` between `from` and `to`, nested into each `mod name { … }`; inner attributes
 * (`#![…]`) are left out. An impl's items are read as a module's are: its key keeps only the items that aren't ghost,
 * an impl that holds nothing that runs (only type aliases and spec or proof functions) is ghost, and so is an inherent
 * impl left empty, as a plain build leaves one whose functions were all spec or proof.
 */
function expandedItems(text, from = 0, to = text.length, mask = maskRust(text), context = {}) {
    const { code } = mask;
    const prepared = context.prepared ?? prepare(text, mask);
    const { clean, keyed } = prepared;
    context = { ...context, prepared };
    const path = context.path ?? "";
    const items = [];
    let at = from;
    while (at < to) {
        while (at < to && /\s/.test(code[at]))
            at++;
        if (at >= to)
            break;
        const inner = /^#\s*!\s*\[/.exec(code.slice(at, at + 8));
        if (inner) {
            at = closingBracket(code, at + inner[0].length - 1);
            continue;
        }
        // The item's own outer attributes, whose text in `keyed` has Verus's blanked.
        const start = at;
        let ghost = false;
        let structural = false;
        for (;;) {
            while (at < to && /\s/.test(code[at]))
                at++;
            const outer = /^#\s*\[/.exec(code.slice(at, at + 4));
            if (!outer)
                break;
            const end = closingBracket(code, at + outer[0].length - 1);
            const attribute = clean.slice(at, end);
            if (ghostMarker.test(attribute))
                ghost = true;
            if (structuralWrapper.test(attribute))
                structural = true;
            at = end;
        }
        const itemStart = at;
        let depth = 0;
        let end = to;
        let body = -1;
        for (; at < to; at++) {
            const char = code[at];
            if (char === "(" || char === "[" || char === "{") {
                if (char === "{" && depth === 0 && body < 0)
                    body = at;
                depth++;
            }
            else if (char === ")" || char === "]" || char === "}") {
                depth--;
                if (char === "}" && depth === 0) {
                    end = at + 1;
                    let next = end;
                    while (next < to && /\s/.test(code[next]))
                        next++;
                    if (code[next] === ";")
                        end = next + 1;
                    break;
                }
            }
            else if (char === ";" && depth === 0) {
                end = at + 1;
                break;
            }
        }
        at = end;
        // Spaces only where both pretty printers put them alike: none inside brackets' edges, one elsewhere.
        const collapse = (piece) => piece.replace(/\s+/g, " ").replace(/([({[]) /g, "$1").replace(/ ([)}\]])/g, "$1").trim();
        const head = collapse(keyed.slice(itemStart, body < 0 ? end : body));
        const module = /^(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)$/.exec(head)?.[1];
        if (module !== undefined && body >= 0) {
            items.push({ key: `mod ${module}`, ghost, module, items: expandedItems(text, body + 1, end - 1, mask, { ...context, path: `${path}::${module}` }) });
            continue;
        }
        const container = body >= 0 ? /^(?:pub(?:\s*\([^)]*\))?\s+)?(?:unsafe\s+|auto\s+)*(impl|trait)\b/.exec(head)?.[1] : undefined;
        if (container !== undefined) {
            const members = expandedItems(text, body + 1, end - 1, mask, { ...context, path: `${path}::${container}` });
            const running = members.filter(entry => !entry.ghost && !erasedLeftover(entry.key));
            const nothingRuns = members.length > 0 && members.every(entry => entry.ghost || /^type\b/.test(entry.key) || erasedLeftover(entry.key));
            const inherent = container === "impl" && !/\bfor\b/.test(withoutGenerics(head));
            items.push({ key: `${keyOf(prepared, [[start, body]])} {${running.map(entry => entry.key).join(" ")}}`, ghost: ghost || (container === "impl" && (nothingRuns || (inherent && !running.length))), items: members, head, heading: keyOf(prepared, [[start, body]]) });
            continue;
        }
        // What `#[derive(Structural)]` writes for the verifier alone: a const block of `Structural` impls, a marker vstd
        // reads, each with nothing in it but the check that every field is Structural too.
        if (structural && body >= 0 && /^const _ ?: ?\(\) ?=$/.test(head)) {
            const inner = expandedItems(text, body + 1, closingBracket(code, body) - 1, mask, context);
            if (inner.length > 0 && inner.every(entry => entry.head !== undefined && structuralImpl.test(entry.head) && entry.items.length > 0 && entry.items.every(member => structuralCheck.test(member.key)))) {
                items.push({ key: keyOf(prepared, [[start, end]]), ghost: true });
                continue;
            }
        }
        const name = /^(?:pub(?:\s*\([^)]*\))?\s+)?(?:(?:const|async|unsafe|default|extern\s+"[^"]*")\s+)*(?:fn|const)\s+([A-Za-z_][A-Za-z0-9_]*)/.exec(head)?.[1];
        // A function an earlier pass marks ghost, left in the erased pass as a stub with no marker and no signature.
        const stub = name !== undefined && body >= 0 && context.ghostNames?.has(`${path}::${name}`) === true && erasedStub.test(collapse(clean.slice(body, end)));
        items.push({ key: keyOf(prepared, [[start, end]]), ghost: ghost || stub, ...name === undefined ? {} : { name } });
    }
    return items;
}
/** The functions `items` (an earlier pass of Verus's expansion) mark ghost, as `<module path>::<name>`, `::impl::` before a method's name. */
function ghostNames(items, path = "") {
    const names = new Set();
    for (const item of items) {
        if (item.module !== undefined)
            for (const name of ghostNames(item.items, `${path}::${item.module}`))
                names.add(name);
        else if (item.items !== undefined)
            for (const name of ghostNames(item.items, `${path}::${/^(?:pub(?:\s*\([^)]*\))?\s+)?(?:unsafe\s+|auto\s+)*trait\b/.test(item.key) ? "trait" : "impl"}`))
                names.add(name);
        else if (item.ghost && item.name !== undefined)
            names.add(`${path}::${item.name}`);
    }
    return names;
}
/**
 * Verus prints each crate it compiles once for each of its two passes; of the last crate's, the first still carries
 * Verus's markers on everything ghost. (A binary's run compiles its package's library first, which prints its own two.)
 */
function firstPass(output) {
    const starts = [...output.matchAll(/^#!\[feature\(prelude_import\)\]/gm)].map(match => match.index);
    return starts.length > 1 ? output.slice(starts.at(-2), starts.at(-1)) : undefined;
}
/** `text` with every `<…>` it holds left out, nested ones included, read bracket by bracket (`->` and `=>` are no brackets). */
function withoutGenerics(text) {
    let out = "";
    let depth = 0;
    for (let at = 0; at < text.length; at++) {
        const char = text[at];
        if (char === "<")
            depth++;
        else if (char === ">" && text[at - 1] !== "-" && text[at - 1] !== "=")
            depth = Math.max(0, depth - 1);
        else if (depth === 0)
            out += char;
    }
    return out;
}
/** Verus prints the crate once for each pass; the last is the one with the ghost code erased, the code the build compiles. */
function erasedPass(output) {
    const starts = [...output.matchAll(/^#!\[feature\(prelude_import\)\]/gm)].map(match => match.index);
    if (!starts.length)
        return undefined;
    const last = output.slice(starts.at(-1));
    return /::vstd::prelude::(?:requires|ensures)\(/.test(last) ? undefined : last;
}
/** What erasing a ghost item leaves behind in Verus's expansion: an empty `const _`, which does nothing. */
function erasedLeftover(key) {
    return /^const _ ?: ?\( ?\) ?= ?\( ?\) ?;$/.test(key);
}
/** An item's key without the `#[allow(…)]` lint attributes it starts with, which change nothing it compiles to. */
const withoutLints = (key) => key.replace(/^(?:#\[allow\([^()\]]*\)\] ?)+/, "");
/** Whether a use tree renames anything with `as`, which stands in it as a whole word. */
const renames = (tree) => mentions(tree, "as");
/** The paths a use tree, spaces removed, names (see useTreePaths); undefined for a glob or a rename. */
function readUseTree(tree) {
    return tree.includes("*") || renames(tree) ? undefined : useTreePaths(tree);
}
/**
 * Where an imported path written in the module `module` (`backend::handlers`, as Rust names it) can lead, as a full path:
 * from the crate root (`crate::`), from the module or a module above it (`self::`, `super::`), or from a crate it
 * depends on, or a module the import's first segment names in `module`.
 */
function fullPaths(path, module, crate) {
    const segments = path.split("::");
    if (segments[0] === "")
        return [rustName(segments.slice(1).join("::"))];
    if (segments[0] === "crate")
        return [rustName([crate, ...segments.slice(1)].join("::"))];
    let base = module.split("::");
    let at = 0;
    if (segments[0] === "self")
        at = 1;
    else if (segments[0] === "super") {
        while (segments[at] === "super") {
            base = base.slice(0, -1);
            at++;
        }
    }
    else
        return [rustName([...base, ...segments].join("::")), rustName(segments.join("::"))];
    return [rustName([...base, ...segments.slice(at)].join("::"))];
}
/**
 * A `use` the verifier alone may see: `use ::vstd::prelude::*;`, written with its leading `::`, which only a crate can
 * answer (a bare `vstd` is any name the module has first, `use crate::evil as vstd;` among them, and on edition 2015
 * `::vstd` is the crate root's), when `::vstd` is vstd itself (`trusted`), one whose path starts at the crate's spec module,
 * `crate::verus_specs::…`, and, with `scope`, one that renames nothing, holds no glob, and whose every name is, by its
 * full path in Verus's log, a spec or proof function, or a trait whose every method is one, and at which a plain build
 * finds nothing (see GhostScope): ghost code, which the build erases and code that runs can't call, so it can't stand in
 * for something the build calls. Anything else (a type, a trait with a method that runs, a function that runs, a glob,
 * an `as`, a ghost item's path that also holds something the build compiles) could bring in, under a name the build
 * gives to something else, an item that runs.
 */
const ghostUse = (key, module, scope) => {
    const use = /^(?:pub(?:\s*\([^)]*\))?\s+)?use\s+([^]*);$/.exec(withoutLints(key))?.[1];
    if (use === undefined)
        return false;
    const tree = use.trim().replace(/\s*(::|[{},])\s*/g, "$1");
    if (tree === "::vstd::prelude::*" && scope?.edition !== "2015") {
        scope?.externs?.add("vstd");
        return scope?.trusted?.has("vstd") === true;
    }
    if (renames(tree))
        return false;
    if (/^crate::verus_specs(?:::|$)/.test(tree))
        return true;
    const paths = readUseTree(tree);
    if (paths === undefined || scope === undefined || module === undefined)
        return false;
    return paths.length > 0 && paths.every(path => {
        const candidates = fullPaths(path, module, scope.crate);
        if (!candidates.some(full => scope.ghost.has(full)))
            return false;
        for (const full of candidates)
            scope.imported?.add(full);
        return scope.resolving !== undefined && !candidates.some(full => scope.resolving.has(full));
    });
};
/** Why a `use` only the verifier compiles isn't one it may have alone, for the line that reports it. */
function useReason(key, module, scope) {
    const tree = /^(?:pub(?:\s*\([^)]*\))?\s+)?use\s+([^]*);$/.exec(withoutLints(key))?.[1]?.trim().replace(/\s*(::|[{},])\s*/g, "$1");
    if (tree === undefined)
        return "";
    if (renames(tree))
        return "; a verifier-only use renames nothing";
    if (/^(?:::)?vstd::prelude::\*$/.test(tree)) {
        if (scope?.edition === "2015")
            return "; on edition 2015 `::vstd` is the crate root's, so import vstd's prelude for the build too";
        if (tree.startsWith("::"))
            return scope === undefined ? "; Verus's log couldn't be read, so what `::vstd` binds here wasn't checked: import its prelude for the build too" : "; `::vstd` here isn't the crates.io vstd the installed `cargo verus new` writes, as the line on what `::vstd` binds says, so import its prelude for the build too";
        return "; write it `use ::vstd::prelude::*;`, with its leading `::`, which only a crate answers: a bare `vstd` is any name the module has first";
    }
    const paths = readUseTree(tree);
    if (paths === undefined)
        return "; a verifier-only use has no glob but `::vstd::prelude::*` and the spec module's";
    if (scope === undefined || module === undefined)
        return "; Verus's log, which says what is ghost, couldn't be read";
    const others = paths.filter(path => !fullPaths(path, module, scope.crate).some(full => scope.ghost.has(full)));
    if (others.length)
        return `; ${others.map(printedPath).join(", ")} ${others.length === 1 ? "isn't a spec or proof function, or a trait of only those," : "aren't spec or proof functions, or traits of only those,"} at a path where Verus's log holds nothing else, so import ${others.length === 1 ? "it" : "them"} for the build too, or name ${others.length === 1 ? "it" : "them"} by full path in ghost code`;
    const built = paths.filter(path => scope.resolving === undefined || fullPaths(path, module, scope.crate).some(full => scope.resolving.has(full)));
    if (scope.resolving === undefined)
        return "; whether a plain build finds something at its path wasn't checked, so it may bring in, for the verifier alone, an item the build has there";
    const unbound = [...new Set(built.flatMap(path => fullPaths(path, module, scope.crate)).map(full => full.split("::")[0]).filter(first => first !== scope.crate && scope.externs?.has(first) && !scope.trusted?.has(first)))];
    return `; a plain build finds something at ${built.map(printedPath).join(", ")} too (a function, type, trait, type alias, const, module or macro), which a use brings in with the ghost item, for the verifier alone${unbound.length ? ` (${unbound.map(name => `\`::${name}\``).join(", ")} isn't exactly the crate Verus's log names ${unbound.join(", ")}, as the line on what it binds says, so a trait there must have nothing at all at its path)` : ""}: name the ghost item by full path in ghost code`;
}
/** A `use` inside the spec module that makes something visible outside it: `pub use`, `pub(crate) use` and the like. */
const reExport = (key) => /^pub\b(?:\s*\([^)]*\))?\s*use\b/.test(key);
/**
 * What in the spec module (or a module inside it) isn't ghost, as lines to print: anything that runs, and any `pub use`,
 * which would let code outside reach, under the spec module's name, an item the build compiles elsewhere.
 */
function specModuleProblems(items, path, scope) {
    const out = [];
    for (const inner of items) {
        if (inner.module !== undefined)
            out.push(...specModuleProblems(inner.items, `${path}::${inner.module}`, scope));
        else if (reExport(inner.key) && !ghostUse(inner.key.replace(/^pub\b(?:\s*\([^)]*\))?\s*/, ""), undefined, scope))
            out.push(`RE-EXPORT FROM THE SPEC MODULE ${printedPath(path)}: ${short(inner.key)}  (a pub use there lets verifier-only code reach something the build compiles elsewhere under the spec module's name)`);
        else if (!inner.ghost && !erasedLeftover(inner.key) && !/^use\b/.test(inner.key))
            out.push(`RUNS IN THE SPEC MODULE ${printedPath(path)}: ${short(inner.key)}  (the spec module is compiled only for the verifier, so nothing in it may run: only specs and lemmas)`);
    }
    return out;
}
const short = (key) => key.length > 140 ? `${key.slice(0, 140)}…` : key;
/**
 * What differs between a plain build's expansion and the verifier's, as lines to print: each item the build compiles
 * and the verifier doesn't, each item only the verifier compiles that isn't ghost, a ghost `use` or the spec module, and
 * anything in the spec module that runs.
 */
function expansionDifferences(plain, verifier, path = "crate", top = true, scope, module = scope?.crate, buildOnly) {
    if (top && buildOnly !== undefined)
        buildOnly = { ...buildOnly, modules: new Map(buildOnly.modules), uses: allUses(plain) };
    const out = [];
    // The items that are neither a module nor an impl or trait are matched by key, in order (see matchedInOrder).
    const plainItems = plain.filter(item => item.module === undefined && item.heading === undefined);
    const verifierKeys = verifier.filter(item => item.module === undefined && item.heading === undefined).map(item => item.key);
    const matched = matchedInOrder(plainItems.map(item => item.key), verifierKeys);
    const compiledOut = compiledOutCounts(plainItems.map(item => item.key), verifierKeys);
    let flat = 0;
    const plainModules = new Map(plain.filter(item => item.module !== undefined).map(item => [item.module, item]));
    // Impls and traits are paired by their heads, in order, and compared member by member.
    const plainContainers = plain.filter(item => item.heading !== undefined);
    for (const item of verifier) {
        if (item.heading !== undefined) {
            const at = plainContainers.findIndex(other => other.heading === item.heading);
            if (at === -1) {
                if (!item.ghost)
                    out.push(`COMPILED ONLY FOR THE VERIFIER ${printedPath(path)}: ${short(item.key)}  (the build compiles something else here, so what the verifier checks isn't what ships)`);
                continue;
            }
            const [other] = plainContainers.splice(at, 1);
            out.push(...memberDifferences(other.items, item.items, `${path}: ${short(item.heading)}`));
            continue;
        }
        if (item.module !== undefined) {
            const other = plainModules.get(item.module);
            plainModules.delete(item.module);
            if (other)
                out.push(...expansionDifferences(other.items, item.items, `${path}::${item.module}`, false, scope, module === undefined ? undefined : `${module}::${item.module}`, buildOnly));
            else if (top && item.module === "verus_specs")
                out.push(...specModuleProblems(item.items, `${path}::verus_specs`, scope));
            else
                out.push(`COMPILED ONLY FOR THE VERIFIER ${printedPath(path)}: mod ${item.module}  (the build never compiles it, so what the verifier checks there isn't what ships)`);
            continue;
        }
        if (matched[flat++])
            continue;
        if (!item.ghost && !ghostUse(item.key, module, scope) && !erasedLeftover(item.key))
            out.push(`COMPILED ONLY FOR THE VERIFIER ${printedPath(path)}: ${short(item.key)}  (the build compiles something else here, so what the verifier checks isn't what ships${/^(?:pub(?:\s*\([^)]*\))?\s+)?use\b/.test(withoutLints(item.key)) ? useReason(item.key, module, scope) : ""})`);
    }
    for (const [index, item] of plainItems.entries())
        for (let copy = 0; copy < compiledOut[index]; copy++)
            out.push(`COMPILED OUT UNDER THE VERIFIER ${printedPath(path)}: ${short(item.key)}  (the build ships it and no proof sees it)`);
    for (const other of plainContainers)
        out.push(`COMPILED OUT UNDER THE VERIFIER ${printedPath(path)}: ${short(other.key)}  (the build ships it and no proof sees it)`);
    for (const [name, other] of plainModules) {
        const listed = buildOnly?.modules.get(name) ?? 0;
        if (listed > 0) {
            buildOnly.modules.set(name, listed - 1);
            out.push(...buildOnlyProblems(name, other, verifier, path, buildOnly.uses));
        }
        else
            out.push(`COMPILED OUT UNDER THE VERIFIER ${printedPath(path)}: mod ${name}  (the build ships it and no proof sees it)`);
    }
    return out;
}
/** Every `use` item of `items`, however deep their modules go. */
function allUses(items) {
    return items.flatMap(item => item.module !== undefined ? allUses(item.items) : /^(?:pub(?:\([^)]*\))? )?use\b/.test(withoutAttributes(item.key)) ? [withoutAttributes(item.key)] : []);
}
/** An item's key without the outer attributes it starts with. */
function withoutAttributes(key) {
    let text = key;
    while (text.startsWith("#[")) {
        let depth = 0;
        let quoted = false;
        let at = 1;
        for (; at < text.length; at++) {
            const char = text[at];
            if (quoted) {
                if (char === "\\")
                    at++;
                else if (char === "\"")
                    quoted = false;
            }
            else if (char === "\"")
                quoted = true;
            else if (char === "[")
                depth++;
            else if (char === "]" && --depth === 0)
                break;
        }
        text = text.slice(at + 1).trimStart();
    }
    return text;
}
/** The name an item binds in its module: a module's, a function's, a type's, a trait's, a const's, a static's, a macro's, or the last name a `use` brings in. */
function boundNames(item) {
    if (item.module !== undefined)
        return [item.module];
    const text = withoutAttributes(item.key);
    const named = /^(?:pub(?:\([^)]*\))? )?(?:(?:const|async|unsafe|default|auto|extern "[^"]*") )*(?:fn|struct|enum|union|trait|type|const|static|mod|macro_rules!) ?(?:mut )?([A-Za-z_][A-Za-z0-9_]*)/.exec(text)?.[1];
    if (named !== undefined)
        return [named];
    const use = /^(?:pub(?:\([^)]*\))? )?use ([^]*);$/.exec(text)?.[1];
    if (use === undefined)
        return [];
    return [...use.matchAll(/([A-Za-z_][A-Za-z0-9_]*)\s*(?=[,}]|$)/g)].map(match => match[1]).filter(name => name !== "self");
}
/** The stretches of masked Rust `code` that are `macro_rules!` definitions, whose tokens are a pattern, not items. */
function macroDefinitions(code) {
    return [...code.matchAll(/\bmacro_rules\s*!\s*[A-Za-z_][A-Za-z0-9_]*\s*[{([]/g)].map(match => ({ start: match.index, end: closingBracket(code, match.index + match[0].length - 1) }));
}
/**
 * How many functions masked Rust `code` holds directly between offsets `open` (a body's `{`) and `close` (its `}`): an
 * impl's or a trait's own `fn` items, never one in a function's body. One pass over the body.
 */
function functionCount(code, open, close) {
    const body = code.slice(open + 1, close);
    const heads = itemHeads(body);
    let count = 0;
    let depth = 0;
    let next = 0;
    for (let at = 0; at < body.length && next < heads.length; at++) {
        while (next < heads.length && heads[next] === at) {
            if (depth === 0) {
                // Past the visibility and qualifiers to the item's keyword.
                let read = at;
                for (;;) {
                    while (/\s/.test(body[read] ?? ""))
                        read++;
                    if (body[read] === "(") {
                        read = body.indexOf(")", read) + 1 || body.length;
                        continue;
                    }
                    let end = read;
                    while (/[A-Za-z0-9_]/.test(body[end] ?? ""))
                        end++;
                    const word = body.slice(read, end);
                    if (word === "fn")
                        count++;
                    if (!["pub", "const", "async", "unsafe", "default", "extern"].includes(word) || end === read)
                        break;
                    read = end;
                }
            }
            next++;
        }
        if (body[at] === "{" || body[at] === "(" || body[at] === "[")
            depth++;
        else if (body[at] === "}" || body[at] === ")" || body[at] === "]")
            depth--;
    }
    return count;
}
/**
 * Where each of `positions` of masked Rust `code` sits: the modules around it, outermost first, and whether it sits
 * directly in a module (or at the top) rather than in a block (a function's body, a const block, an impl's or a trait's
 * body, or any module inside one). A module written in a block is part of the block, and `macro_rules!` definitions
 * hold no modules.
 */
function placesOf(code, positions) {
    const macros = macroDefinitions(code);
    const mods = [...code.matchAll(/\bmod\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{/g)].filter(match => !macros.some(macro => macro.start <= match.index && match.index < macro.end)).map(match => ({ name: match[1], at: match.index, open: match.index + match[0].length - 1 }));
    // The innermost open brace around each module and each position, read in one pass. A `verus! { … }` call's braces
    // hold items as its module does, so they enclose nothing.
    const transparent = new Set([...code.matchAll(/(?<![A-Za-z0-9_:])verus\s*!\s*\{/g)].map(match => match.index + match[0].length - 1));
    const enclosing = new Map();
    const wanted = [...new Set([...mods.map(mod => mod.at), ...positions])].sort((a, b) => a - b);
    const stack = [];
    let next = 0;
    const settle = (at) => {
        while (next < wanted.length && wanted[next] === at) {
            let inner;
            for (let index = stack.length - 1; index >= 0 && inner === undefined; index--)
                if (!transparent.has(stack[index]))
                    inner = stack[index];
            enclosing.set(wanted[next++], inner);
        }
    };
    for (let at = 0; at < code.length && next < wanted.length; at++) {
        settle(at);
        if (code[at] === "{")
            stack.push(at);
        else if (code[at] === "}")
            stack.pop();
    }
    settle(code.length);
    const moduleBraces = new Map();
    for (const mod of mods) {
        const around = enclosing.get(mod.at);
        if (around === undefined || moduleBraces.has(around))
            moduleBraces.set(mod.open, mod);
    }
    const modulesAround = (open) => {
        const names = [];
        for (let brace = open; brace !== undefined && moduleBraces.has(brace);) {
            const mod = moduleBraces.get(brace);
            names.unshift(mod.name);
            brace = enclosing.get(mod.at);
        }
        return names;
    };
    return new Map(positions.map(at => {
        const around = enclosing.get(at);
        return [at, { modules: modulesAround(around), direct: around === undefined || moduleBraces.has(around), enclosing: around ?? -1 }];
    }));
}
/**
 * Every impl of Rust `text` (a build's expansion), wherever it is written: in a module, or in a function's body or a
 * const block, where an impl applies all the same. An `impl` counts where an item may start: at the start, after a `;`,
 * a brace or an attribute's `]`, with `unsafe` or `default` before it. The impls of a `macro_rules!` definition are a
 * pattern, and are left out. Only a module that is itself directly in a module counts as one: a module written in a
 * block is part of the block.
 */
function implsIn(text, mask = maskRust(text)) {
    const { code } = mask;
    const macros = macroDefinitions(code);
    const outsideMacros = (at) => !macros.some(macro => macro.start <= at && at < macro.end);
    const previous = (at) => {
        let back = at - 1;
        while (back >= 0 && /\s/.test(code[back]))
            back--;
        return back;
    };
    const candidates = [];
    for (const match of code.matchAll(/\bimpl\b/g)) {
        if (!outsideMacros(match.index))
            continue;
        let start = match.index;
        let back = previous(start);
        for (;;) {
            const word = wordEndingAt(code, back);
            if (word !== "unsafe" && word !== "default")
                break;
            start = back + 1 - word.length;
            back = previous(start);
        }
        if (back < 0 || ";{}]".includes(code[back]))
            candidates.push({ start, keyword: match.index });
    }
    const places = placesOf(code, candidates.map(found => found.start));
    return candidates.map(({ start, keyword }) => {
        let at = keyword + 4;
        while (/\s/.test(code[at] ?? ""))
            at++;
        if (code[at] === "<") {
            let depth = 0;
            for (; at < code.length; at++) {
                if (code[at] === "<")
                    depth++;
                else if (code[at] === ">" && code[at - 1] !== "-" && code[at - 1] !== "=" && --depth === 0) {
                    at++;
                    break;
                }
            }
        }
        let open = at;
        while (open < code.length && code[open] !== "{" && code[open] !== ";")
            open++;
        const place = places.get(start);
        let boundary = start;
        while (boundary > 0 && !";{}".includes(code[boundary - 1]))
            boundary--;
        const close = code[open] === "{" ? closingBracket(code, open) : Math.min(open + 1, code.length);
        return {
            at: start,
            end: close,
            modules: place.modules,
            direct: place.direct,
            enclosing: place.enclosing,
            head: code.slice(start, open).replace(/\s+/g, " ").trim(),
            body: code[open] === "{" ? code.slice(open, close) : "",
            bodyAt: code[open] === "{" ? open : -1,
            attributes: text.slice(boundary, start),
        };
    });
}
/**
 * The trait an impl's head names as written, with its type arguments, spaces, a leading `::` and a negative impl's `!`
 * left out (`core::clone::Clone`, `From<sqlx::Error>`), or none for an inherent impl.
 */
function implTraitWritten(head) {
    return implParts(head)?.trait;
}
/** The type an impl's head names it for as written, its `where` clause and spaces left out (`Box<P>`, `crate::P`). */
function implSelfWritten(head) {
    return implParts(head)?.self;
}
function implParts(head) {
    let at = /^(?:(?:default|unsafe)\s+)*impl\s*/.exec(head)?.[0].length;
    if (at === undefined)
        return undefined;
    if (head[at] === "<") {
        let depth = 0;
        for (; at < head.length; at++) {
            if (head[at] === "<")
                depth++;
            else if (head[at] === ">" && head[at - 1] !== "-" && head[at - 1] !== "=" && --depth === 0) {
                at++;
                break;
            }
        }
    }
    const rest = head.slice(at);
    let depth = 0;
    for (let index = 0; index < rest.length; index++) {
        if ("<([".includes(rest[index]))
            depth++;
        else if (">)]".includes(rest[index]) && rest[index - 1] !== "-" && rest[index - 1] !== "=")
            depth--;
        else if (depth === 0 && rest.startsWith(" for ", index)) {
            const self = rest.slice(index + 5);
            const where = self.indexOf(" where ");
            return { trait: rest.slice(0, index).replace(/\s+/g, "").replace(/^!/, "").replace(/^::/, ""), self: (where < 0 ? self : self.slice(0, where)).replace(/\s+/g, "") };
        }
    }
    return undefined;
}
/** The trait an impl's head names, as written (its last path segment, a negative impl's `!` left out), and the type it is for, or none for an inherent impl. */
function implTrait(head) {
    const plain = withoutGenerics(head);
    const where = plain.indexOf(" where ");
    const parts = /^((?:default )?unsafe )?(?:default )?impl ?(.*?) for (.*)$/.exec(where < 0 ? plain : plain.slice(0, where));
    return parts ? { unsafe: parts[1] !== undefined, trait: parts[2].replace(/^!/, "").trim().split("::").at(-1).trim(), self: parts[3].trim() } : undefined;
}
/** The attributes that make an item reachable from outside Rust's names: linked by symbol, or installed by the runtime. */
const linkingAttribute = /#\[(?:unsafe\()?(?:no_mangle|export_name|link_section|global_allocator|panic_handler|used)\b/;
/** Every key of `items`, however deep their modules go. */
const allKeys = (items) => items.flatMap(item => item.module !== undefined ? [`mod ${item.module}`, ...allKeys(item.items)] : [item.key]);
/**
 * Why the build-only module `name` at `path`, as the build compiles it (`module`), isn't code verified code can't reach,
 * as lines to print, or none: it must not take the place of an item the verifier compiles under its name (`siblings`),
 * implement any trait, carry an attribute that links or installs an item by other means than its name, or be
 * glob-imported or renamed by a `use` (`uses`) into a module other code lives in.
 */
function buildOnlyProblems(name, module, siblings, path, uses) {
    const out = [];
    const where = `BUILD-ONLY MODULE ${printedPath(path)}::${name}`;
    const why = "(verified code can't reach a module only the build compiles only as long as it stays out of every name and trait verified code uses)";
    if (siblings.some(item => boundNames(item).includes(name)))
        out.push(`${where}: the verifier compiles another item named ${name} in its place  ${why}`);
    // No trait impl at all, wherever in the module it is written (a function's body or a derive's const block included):
    // an impl reaches past the module through its trait, on any type, and verified code may rely on that trait's
    // contract or run the impl (a Drop) without naming the module.
    const heads = new Set(allKeys(module.items).flatMap(key => implsIn(key)).filter(impl => implTrait(impl.head) !== undefined).map(impl => impl.head));
    for (const head of heads)
        out.push(`${where}: ${short(head)} implements a trait, which reaches past the module  ${why}`);
    const linking = allKeys(module.items).find(key => linkingAttribute.test(key));
    if (linking !== undefined)
        out.push(`${where}: ${short(linking)} carries an attribute that links or installs it outside Rust's names  ${why}`);
    for (const use of uses) {
        if (globsOrRenames(use, name))
            out.push(`${where}: ${short(use)} glob-imports or renames it  ${why}`);
    }
    return out;
}
/**
 * What differs between the members of one impl or trait as a plain build and as the verifier compile it: a member only
 * the verifier has must be ghost, and every member the build has must be the verifier's too, ghost or not (a macro
 * may write a stub the build compiles and Verus reads as a spec, which verified code can't call).
 */
function memberDifferences(plain, verifier, where) {
    const out = [];
    const left = new Map();
    for (const member of plain)
        if (!erasedLeftover(member.key))
            left.set(member.key, (left.get(member.key) ?? 0) + 1);
    for (const member of verifier) {
        const count = left.get(member.key) ?? 0;
        if (count > 0)
            left.set(member.key, count - 1);
        else if (!member.ghost && !erasedLeftover(member.key))
            out.push(`COMPILED ONLY FOR THE VERIFIER ${where} { ${short(member.key)} }  (the build compiles something else here, so what the verifier checks isn't what ships)`);
    }
    for (const [key, count] of left)
        for (let index = 0; index < count; index++)
            out.push(`COMPILED OUT UNDER THE VERIFIER ${where} { ${short(key)} }  (the build ships it and no proof sees it)`);
    return out;
}
/** What a build script says that would let it tell a verifier run from a build: the variables cargo-verus sets, or Verus's cfgs. */
const lookingForVerus = /\bRUSTC_WRAPPER\b|__VERUS|\bVERUS_|CARGO_CFG_VERUS|verus/i;
/** Why the build script at `path` is refused, or nothing when it doesn't look for the verifier. */
async function buildScriptProblem(path) {
    const text = await readFile(path, "utf8").catch(() => undefined);
    if (text === undefined)
        return undefined;
    const match = lookingForVerus.exec(maskRust(text).code.replace(/\s+/g, " ") + text.replace(/\s+/g, " "));
    return match ? `BUILD SCRIPT ${printedPath(path)} mentions \`${match[0]}\`: a build script that can tell a verifier run from a build can hand the verifier other cfgs or code than what ships` : undefined;
}
return { expandedItems, ghostNames, firstPass, withoutGenerics, erasedPass, expansionDifferences, macroDefinitions, functionCount, placesOf, implsIn, implTraitWritten, implSelfWritten, implTrait, buildScriptProblem };
})();

// verus-run.ts
const module_readers_verus_run = (() => {
const { printedText } = module_workflows_lib_printed_path;
/** The records cargo's `--message-format=json` writes that say nothing a refutation reads. */
const quietReasons = new Set(["compiler-artifact", "build-script-executed", "build-finished"]);
const isObject = (value) => typeof value === "object" && value !== null && !Array.isArray(value);
const isCount = (value) => typeof value === "number" && Number.isInteger(value) && value >= 0;
const isPlace = (value) => typeof value === "number" && Number.isInteger(value) && value >= 1;
/** A cargo compiler-message's diagnostic, or undefined when it doesn't hold what one holds. */
function diagnosticOf(record) {
    const target = record.target;
    const message = record.message;
    if (typeof record.package_id !== "string")
        return undefined;
    if (!isObject(target) || typeof target.name !== "string" || !Array.isArray(target.kind) || !target.kind.every(kind => typeof kind === "string"))
        return undefined;
    if (!isObject(message) || typeof message.level !== "string" || typeof message.message !== "string" || !Array.isArray(message.spans))
        return undefined;
    const spans = [];
    for (const span of message.spans) {
        if (!isObject(span) || typeof span.file_name !== "string" || typeof span.is_primary !== "boolean")
            return undefined;
        if (!isPlace(span.line_start) || !isPlace(span.column_start) || !isPlace(span.line_end) || !isPlace(span.column_end))
            return undefined;
        spans.push({ file: span.file_name, lineStart: span.line_start, columnStart: span.column_start, lineEnd: span.line_end, columnEnd: span.column_end, primary: span.is_primary });
    }
    return { packageId: record.package_id, target: { name: target.name, kind: target.kind }, level: message.level, message: message.message, spans };
}
/** A Verus `--output-json` document, or undefined when it doesn't hold what one holds. */
function documentOf(value) {
    if (!isObject(value) || !isObject(value["func-details"]) || !isObject(value["verification-results"]))
        return undefined;
    const results = value["verification-results"];
    if (!isCount(results.verified) || !isCount(results.errors) || typeof results["encountered-vir-error"] !== "boolean")
        return undefined;
    if (typeof results["is-verifying-entire-crate"] !== "boolean" || (results.success !== undefined && typeof results.success !== "boolean"))
        return undefined;
    return { functions: Object.keys(value["func-details"]), verified: results.verified, errors: results.errors, virError: results["encountered-vir-error"], entire: results["is-verifying-entire-crate"], success: results.success === true };
}
/**
 * The standard output of `cargo verus verify --message-format=json -- --output-json`, read whole. It holds these lines,
 * as the pinned cargo and Verus write them:
 * - One JSON line per cargo record (`{"reason": …}`). A `compiler-message` gives a diagnostic with its package, target,
 *   level and spans. A compiler-artifact, build-script-executed or build-finished record says nothing a refutation reads.
 * - Verus's JSON document for each crate it was given `--output-json` for, over many lines from a line `{` to a line `}`.
 * - Verus's plain `verification results:: N verified, M errors` line for a crate it wasn't given that flag for, such as
 *   vstd, and blank lines.
 * Every other line, a record of another reason, and a record or document that doesn't hold what it must, is unread,
 * named in the words the caller prints. `quiet` is the reasons of the records read as saying nothing.
 */
function readVerusRun(stdout, quiet = quietReasons) {
    const diagnostics = [];
    const documents = [];
    const unread = [];
    const lines = stdout.split(/\r?\n/);
    for (let at = 0; at < lines.length; at++) {
        const line = lines[at];
        if (!line.trim() || /^verification results:: \d+ verified, \d+ errors?$/.test(line.trim()))
            continue;
        if (line === "{") {
            const end = lines.indexOf("}", at);
            if (end < 0) {
                unread.push("a Verus document that never ends");
                break;
            }
            let parsed;
            try {
                parsed = JSON.parse(lines.slice(at, end + 1).join("\n"));
            }
            catch {
                parsed = undefined;
            }
            const document = documentOf(parsed);
            if (document === undefined)
                unread.push(`a Verus document that isn't one, at line ${at + 1}`);
            else
                documents.push(document);
            at = end;
            continue;
        }
        let record;
        try {
            record = line.startsWith("{") ? JSON.parse(line) : undefined;
        }
        catch {
            record = undefined;
        }
        if (!isObject(record) || typeof record.reason !== "string") {
            unread.push(`"${printedText(line.slice(0, 200))}${line.length > 200 ? "…" : ""}"`);
            continue;
        }
        if (quiet.has(record.reason))
            continue;
        if (record.reason !== "compiler-message") {
            unread.push(`a cargo record of reason "${printedText(record.reason)}"`);
            continue;
        }
        const diagnostic = diagnosticOf(record);
        if (diagnostic === undefined)
            unread.push(`a compiler-message that isn't one, at line ${at + 1}`);
        else
            diagnostics.push(diagnostic);
    }
    return { records: { diagnostics, documents }, unread };
}
/**
 * The standard output of a plain `cargo verus verify -- --output-json` run, whose root package's crates alone are given
 * `--output-json`, read whole: Verus's JSON document of each crate it was given the flag for, over many lines from a
 * line `{` to a line `}`, and the plain `verification results:: N verified, M errors` lines of the crates of other
 * packages. A cargo record of any reason or any other line, which a plain run's standard output never holds, is unread.
 */
function readVerusDocuments(stdout) {
    const read = readVerusRun(stdout, new Set());
    return { records: read.records.documents, unread: [...read.unread, ...read.records.diagnostics.map(diagnostic => `a cargo compiler-message, which a plain run never prints there: ${printedText(diagnostic.message.slice(0, 200))}`)] };
}
/**
 * The atoms the pinned Verus's VIR printer stopped on, from a run's standard error read whole: each is its sise
 * serializer's panic, Rust's `thread '…' panicked at …/sise-0.8.0/src/serializer.rs:146:9:` line (the pinned sise's
 * `assert!(crate::check_atom(atom), "invalid atom {:?}", atom)`), and then, on the next line, `invalid atom "<atom>"`,
 * the atom as Rust's Debug writes a string. Any other line, `invalid atom` without that panic before it among them,
 * is none.
 */
function readPrinterStops(stderr) {
    const lines = stderr.split(/\r?\n/);
    return lines.flatMap((line, at) => {
        if (!/^thread '[^']*'(?: \(\d+\))? panicked at .*[\\/]sise-0\.8\.0[\\/]src[\\/]serializer\.rs:146:9:$/.test(line))
            return [];
        const atom = /^invalid atom "((?:[^"\\]|\\.)*)"$/.exec(lines[at + 1] ?? "");
        return atom === null ? [] : [atom[1]];
    });
}
return { readVerusRun, readVerusDocuments, readPrinterStops };
})();

// ledger-record-rules.ts
const module_trust_ledger_record_rules = (() => {
/**
 * `ledger` with the obligation `fact` recorded: something the account has to check, of its kind and key, enumerated
 * from its source; and, when that source isn't one the ledger holds, `unknown`, the line refusing it.
 */
function withObligation(fact, ledger, unknown) {
    // Recording an obligation adds it with the kind, key and source given, so only evidence of that kind and key covers it, and a refusal exactly when its source wasn't given
    //@ ensures \result.obligations === ledger.obligations.concat([fact])
    //@ ensures ledger.sources.includes(fact.source) ==> \result.refusals === ledger.refusals
    //@ ensures !ledger.sources.includes(fact.source) ==> \result.refusals === ledger.refusals.concat([unknown])
    //@ ensures \result.sources === ledger.sources && \result.empty === ledger.empty && \result.evidence === ledger.evidence && \result.unread === ledger.unread && \result.incomplete === ledger.incomplete
    const refusals = !ledger.sources.includes(fact.source) ? ledger.refusals.concat([unknown]) : ledger.refusals;
    return { sources: ledger.sources, empty: ledger.empty, obligations: ledger.obligations.concat([fact]), evidence: ledger.evidence, refusals: refusals, unread: ledger.unread, incomplete: ledger.incomplete };
}
/** `ledger` with evidence recorded: what the tools' own output shows was checked, of `fact`'s kind and key, seen at its where. */
function withEvidence(fact, ledger) {
    // Recording evidence adds it with the kind and key given and no source, so it covers only an obligation of that kind and key, whatever source the obligation came from
    //@ ensures \result.evidence === ledger.evidence.concat([{ kind: fact.kind, key: fact.key, source: "", where: fact.where }])
    //@ ensures \result.sources === ledger.sources && \result.empty === ledger.empty && \result.obligations === ledger.obligations && \result.refusals === ledger.refusals && \result.unread === ledger.unread && \result.incomplete === ledger.incomplete
    const recorded = { kind: fact.kind, key: fact.key, source: "", where: fact.where };
    return { sources: ledger.sources, empty: ledger.empty, obligations: ledger.obligations, evidence: ledger.evidence.concat([recorded]), refusals: ledger.refusals, unread: ledger.unread, incomplete: ledger.incomplete };
}
/** `ledger` with `name` recorded as a source the account was given: added at the end, unless the ledger holds it. */
function withSource(name, ledger) {
    // Recording a source adds it at the end only when the ledger doesn't hold it, so each source is recorded once
    //@ ensures \result.sources.includes(name)
    //@ ensures ledger.sources.includes(name) ==> \result === ledger
    //@ ensures !ledger.sources.includes(name) ==> \result.sources === ledger.sources.concat([name])
    //@ ensures \result.empty === ledger.empty && \result.obligations === ledger.obligations && \result.evidence === ledger.evidence && \result.refusals === ledger.refusals && \result.unread === ledger.unread && \result.incomplete === ledger.incomplete
    // Note: a ledger whose sources are each recorded once keeps them so.
    //@ ensures forall(i: nat, forall(j: nat, i < j && j < ledger.sources.length ==> ledger.sources[i] !== ledger.sources[j])) ==> forall(i: nat, forall(j: nat, i < j && j < \result.sources.length ==> \result.sources[i] !== \result.sources[j]))
    if (!ledger.sources.includes(name)) {
        return { sources: ledger.sources.concat([name]), empty: ledger.empty, obligations: ledger.obligations, evidence: ledger.evidence, refusals: ledger.refusals, unread: ledger.unread, incomplete: ledger.incomplete };
    }
    return ledger;
}
/**
 * `ledger` with the source `name` declared to hold nothing to check, by its obligation source; and, when `name` isn't a
 * source the ledger holds, `unknown`, the line refusing it.
 */
function withNothingToCheck(name, ledger, unknown) {
    // Note: the declaration accounts for the source as ledger-rules' accountedFor reads it, and refuses a source the account wasn't given, as an obligation does.
    //@ ensures \result.empty === ledger.empty.concat([name])
    //@ ensures ledger.sources.includes(name) ==> \result.refusals === ledger.refusals
    //@ ensures !ledger.sources.includes(name) ==> \result.refusals === ledger.refusals.concat([unknown])
    //@ ensures \result.sources === ledger.sources && \result.obligations === ledger.obligations && \result.evidence === ledger.evidence && \result.unread === ledger.unread && \result.incomplete === ledger.incomplete
    const refusals = !ledger.sources.includes(name) ? ledger.refusals.concat([unknown]) : ledger.refusals;
    return { sources: ledger.sources, empty: ledger.empty.concat([name]), obligations: ledger.obligations, evidence: ledger.evidence, refusals: refusals, unread: ledger.unread, incomplete: ledger.incomplete };
}
/** `ledger` with `line`, a problem the account found, recorded as a refusal. */
function withRefusal(line, ledger) {
    // Recording a refusal, an unread record or an incomplete read adds its line and changes nothing else, so it only adds a problem and never removes one
    //@ ensures \result.refusals === ledger.refusals.concat([line])
    //@ ensures \result.sources === ledger.sources && \result.empty === ledger.empty && \result.obligations === ledger.obligations && \result.evidence === ledger.evidence && \result.unread === ledger.unread && \result.incomplete === ledger.incomplete
    return { sources: ledger.sources, empty: ledger.empty, obligations: ledger.obligations, evidence: ledger.evidence, refusals: ledger.refusals.concat([line]), unread: ledger.unread, incomplete: ledger.incomplete };
}
/** `ledger` with `line`, a tool record the account can't read, recorded as unread. */
function withUnread(line, ledger) {
    // Recording a refusal, an unread record or an incomplete read adds its line and changes nothing else, so it only adds a problem and never removes one
    //@ ensures \result.unread === ledger.unread.concat([line])
    //@ ensures \result.sources === ledger.sources && \result.empty === ledger.empty && \result.obligations === ledger.obligations && \result.evidence === ledger.evidence && \result.refusals === ledger.refusals && \result.incomplete === ledger.incomplete
    return { sources: ledger.sources, empty: ledger.empty, obligations: ledger.obligations, evidence: ledger.evidence, refusals: ledger.refusals, unread: ledger.unread.concat([line]), incomplete: ledger.incomplete };
}
/** `ledger` with `line`, a source the account couldn't read whole, recorded as incomplete. */
function withIncomplete(line, ledger) {
    // Recording a refusal, an unread record or an incomplete read adds its line and changes nothing else, so it only adds a problem and never removes one
    //@ ensures \result.incomplete === ledger.incomplete.concat([line])
    //@ ensures \result.sources === ledger.sources && \result.empty === ledger.empty && \result.obligations === ledger.obligations && \result.evidence === ledger.evidence && \result.refusals === ledger.refusals && \result.unread === ledger.unread
    return { sources: ledger.sources, empty: ledger.empty, obligations: ledger.obligations, evidence: ledger.evidence, refusals: ledger.refusals, unread: ledger.unread, incomplete: ledger.incomplete.concat([line]) };
}
return { withObligation, withEvidence, withSource, withNothingToCheck, withRefusal, withUnread, withIncomplete };
})();

// ledger-rules.ts
const module_trust_ledger_rules = (() => {
/**
 * The decision behind every trust account's verdict, on plain data. An account records the inputs it was given
 * (sources), what it had to check in them (obligations), what the tools' own output shows was checked (evidence), what
 * it found wrong (refusals), the tool records it couldn't read (unread) and the sources it couldn't read whole
 * (incomplete). It is justified only on positive evidence for every obligation, with every source accounted for:
 * noticing nothing wrong is never enough. ledger.ts prints the lines; this file only decides, so LemmaScript proves it.
 */
/** Whether `among` holds a fact of `fact`'s kind and key. */
function hasMatch(fact, among) {
    //@ type k nat
    // Note: the match rule itself, by kind and key, so a proof that imports this file can apply it.
    //@ ensures \result <==> exists(j: nat, j < among.length && among[j].kind === fact.kind && among[j].key === fact.key)
    let found = false;
    let k = 0;
    while (k < among.length) {
        //@ invariant k <= among.length
        //@ invariant found <==> exists(j: nat, j < k && among[j].kind === fact.kind && among[j].key === fact.key)
        //@ decreases among.length - k
        if (among[k].kind === fact.kind && among[k].key === fact.key)
            found = true;
        k = k + 1;
    }
    return found;
}
/** How many of `facts` have no fact of their kind and key in `among`. */
function unmatchedCount(facts, among) {
    //@ type i nat
    // Note: a count, never negative, that is 0 exactly when every fact has a match, which problemCount's proof uses.
    //@ ensures \result >= 0
    //@ ensures \result === 0 <==> forall(m: nat, m < facts.length ==> exists(j: nat, j < among.length && among[j].kind === facts[m].kind && among[j].key === facts[m].key))
    let count = 0;
    let i = 0;
    while (i < facts.length) {
        //@ invariant i <= facts.length
        //@ invariant count >= 0
        //@ invariant count === 0 <==> forall(m: nat, m < i ==> exists(j: nat, j < among.length && among[j].kind === facts[m].kind && among[j].key === facts[m].key))
        //@ decreases facts.length - i
        if (!hasMatch(facts[i], among))
            count = count + 1;
        i = i + 1;
    }
    return count;
}
/** Whether the source `name` is accounted for: an obligation was enumerated from it, or `empty` lists it. */
function accountedFor(name, obligations, empty) {
    //@ type k nat
    //@ type d nat
    // Note: the rule itself, so a proof that imports this file can apply it.
    //@ ensures \result <==> (exists(j: nat, j < obligations.length && obligations[j].source === name) || exists(d: nat, d < empty.length && empty[d] === name))
    let found = false;
    let k = 0;
    while (k < obligations.length) {
        //@ invariant k <= obligations.length
        //@ invariant found <==> exists(j: nat, j < k && obligations[j].source === name)
        //@ decreases obligations.length - k
        if (obligations[k].source === name)
            found = true;
        k = k + 1;
    }
    let listed = false;
    let d = 0;
    while (d < empty.length) {
        //@ invariant d <= empty.length
        //@ invariant listed <==> exists(e: nat, e < d && empty[e] === name)
        //@ decreases empty.length - d
        if (empty[d] === name)
            listed = true;
        d = d + 1;
    }
    return found || listed;
}
/** How many of `sources` aren't accounted for. */
function unaccountedCount(sources, obligations, empty) {
    //@ type i nat
    // Note: a count, never negative, that is 0 exactly when every source is accounted for, which problemCount's proof uses.
    //@ ensures \result >= 0
    //@ ensures \result === 0 <==> forall(s: nat, s < sources.length ==> (exists(j: nat, j < obligations.length && obligations[j].source === sources[s]) || exists(d: nat, d < empty.length && empty[d] === sources[s])))
    let count = 0;
    let i = 0;
    while (i < sources.length) {
        //@ invariant i <= sources.length
        //@ invariant count >= 0
        //@ invariant count === 0 <==> forall(s: nat, s < i ==> (exists(j: nat, j < obligations.length && obligations[j].source === sources[s]) || exists(d: nat, d < empty.length && empty[d] === sources[s])))
        //@ decreases sources.length - i
        if (!accountedFor(sources[i], obligations, empty))
            count = count + 1;
        i = i + 1;
    }
    return count;
}
/**
 * How many problems the account's verdict names: each refusal, unread record and incomplete source, a missing set of
 * sources, each source not accounted for, each obligation with no evidence of its kind and key, and each piece of
 * evidence with no obligation.
 */
function problemCount(ledger) {
    // Note: a count, never negative, which the verdict's last line names.
    //@ ensures \result >= 0
    // A trust account counts no problem when, and only when, nothing was refused, left unread or read only in part, it has sources, each accounted for, and its obligations and evidence match
    //@ ensures \result === 0 <==> (ledger.refusals.length === 0 && ledger.unread.length === 0 && ledger.incomplete.length === 0 && ledger.sources.length > 0 && forall(s: nat, s < ledger.sources.length ==> (exists(j: nat, j < ledger.obligations.length && ledger.obligations[j].source === ledger.sources[s]) || exists(d: nat, d < ledger.empty.length && ledger.empty[d] === ledger.sources[s]))) && forall(m: nat, m < ledger.obligations.length ==> exists(j: nat, j < ledger.evidence.length && ledger.evidence[j].kind === ledger.obligations[m].kind && ledger.evidence[j].key === ledger.obligations[m].key)) && forall(j: nat, j < ledger.evidence.length ==> exists(m: nat, m < ledger.obligations.length && ledger.obligations[m].kind === ledger.evidence[j].kind && ledger.obligations[m].key === ledger.evidence[j].key)))
    let missing = 0;
    if (ledger.sources.length === 0)
        missing = 1;
    const unaccounted = unaccountedCount(ledger.sources, ledger.obligations, ledger.empty);
    const uncovered = unmatchedCount(ledger.obligations, ledger.evidence);
    const stray = unmatchedCount(ledger.evidence, ledger.obligations);
    return ledger.refusals.length + ledger.unread.length + ledger.incomplete.length + missing + unaccounted + uncovered + stray;
}
/** Whether the account is justified: it has no problem at all. */
function justified(ledger) {
    // A trust account is justified when, and only when, nothing was refused, left unread or read only in part, it has sources, each accounted for, and its obligations and evidence match
    //@ ensures \result <==> (ledger.refusals.length === 0 && ledger.unread.length === 0 && ledger.incomplete.length === 0 && ledger.sources.length > 0 && forall(s: nat, s < ledger.sources.length ==> (exists(j: nat, j < ledger.obligations.length && ledger.obligations[j].source === ledger.sources[s]) || exists(d: nat, d < ledger.empty.length && ledger.empty[d] === ledger.sources[s]))) && forall(m: nat, m < ledger.obligations.length ==> exists(j: nat, j < ledger.evidence.length && ledger.evidence[j].kind === ledger.obligations[m].kind && ledger.evidence[j].key === ledger.obligations[m].key)) && forall(j: nat, j < ledger.evidence.length ==> exists(m: nat, m < ledger.obligations.length && ledger.obligations[m].kind === ledger.evidence[j].kind && ledger.obligations[m].key === ledger.evidence[j].key)))
    return problemCount(ledger) === 0;
}
return { hasMatch, unmatchedCount, accountedFor, unaccountedCount, problemCount, justified };
})();

// ledger.ts
const module_trust_ledger = (() => {
const { withEvidence, withIncomplete, withNothingToCheck, withObligation, withRefusal, withSource, withUnread } = module_trust_ledger_record_rules;
const { accountedFor, hasMatch, justified, problemCount } = module_trust_ledger_rules;
const { printedPath } = module_workflows_lib_printed_path;
/**
 * The ledger a trust account fills as it reads, and the verdict it ends with. An account records each input it was
 * given (a source), each obligation it has to check, which names the source it was enumerated from, and each piece of
 * evidence the tools' own output shows; each problem it finds, each tool record it can't read and each source it can't
 * read whole, printing their lines as it goes. The verdict adds a line for a missing set of sources, each source not
 * accounted for, each obligation with no evidence and each piece of evidence with no obligation, then the last line,
 * which ledger-rules.ts decides: `trust account: justified` only on positive evidence for every obligation, with every
 * source accounted for. A ledger's facts are private to it, so only this module adds to them or reads them, and only a
 * ledger this module made can be judged. Each record goes through ledger-record-rules.ts, which says what it adds. It
 * imports only those two rule files, so the committed trust gate can carry it.
 */
/** The last line of an account that holds, which the prove command and CI read. */
const justifiedLine = "trust account: justified";
/** The line for an obligation no evidence covers. */
const uncoveredLine = (fact) => `UNPROVEN   ${fact.where}  ${fact.kind} ${fact.key}: the tools' output holds no evidence for it`;
/**
 * An entry a reader couldn't read, as an account prints it: without the control sequences and characters a terminal acts
 * on (an ESC or 8-bit CSI sequence whole, then each C0 or C1 control and DEL), and at most 300 code points, ending in `…`
 * when cut, so a line a tool printed can neither drive the terminal nor flood the account.
 */
function displayed(entry) {
    // One pass that keeps at most 300 code points and stops at the 301st, so an entry's size never sets what it allocates.
    const csi = /(?:\u001b\[|\u009b)[0-?]*[ -/]*[@-~]/y;
    let shown = "";
    let kept = 0;
    for (let at = 0; at < entry.length;) {
        csi.lastIndex = at;
        if (csi.test(entry)) {
            at = csi.lastIndex;
            continue;
        }
        const point = entry.codePointAt(at);
        const width = point > 0xffff ? 2 : 1;
        if (point > 0x1f && (point < 0x7f || point > 0x9f)) {
            if (kept === 300)
                return `${shown}…`;
            shown += entry.slice(at, at + width);
            kept++;
        }
        at += width;
    }
    return shown;
}
/** The line refusing a source the account wasn't given, which an obligation or a declaration named. */
const unknownLine = (name) => `UNKNOWN    ${name}: not a source the account was given`;
/** The line for evidence that covers no obligation. */
const strayLine = (fact) => `STRAY      ${fact.where}  ${fact.kind} ${fact.key}: evidence for nothing the account had to check`;
/** One trust account's ledger. A new one has no source, so nothing it could be justified on. */
class TrustLedger {
    #facts = { sources: [], empty: [], obligations: [], evidence: [], refusals: [], unread: [], incomplete: [] };
    /**
     * Records `name`, an input the account was given, which it must account for: by an obligation enumerated from it, or
     * by its obligation source's word that it holds nothing to check. A name given again is recorded once.
     */
    source(name) {
        this.#facts = withSource(name, this.#facts);
    }
    /**
     * Records something the account has to check, enumerated from the source `from`: `kind` names what checks it, `key`
     * which one, so that evidence of the same kind and key, and only that, covers it; `where` is only shown. A source the
     * account wasn't given is a problem, and the line naming it comes back for the account to print.
     */
    obligation(from, kind, key, where) {
        const line = unknownLine(from);
        const known = this.#facts.sources.includes(from);
        this.#facts = withObligation({ kind, key, source: from, where }, this.#facts, line);
        return known ? undefined : line;
    }
    /** Records what the tools' own output shows was checked, for the obligation of the same kind and key. */
    evidence(kind, key, where) {
        this.#facts = withEvidence({ kind, key, source: "", where }, this.#facts);
    }
    /** Records a problem the account found, and gives back `line`, its line, for the account to print. */
    refusal(line) {
        this.#facts = withRefusal(line, this.#facts);
        return line;
    }
    /** Records a tool record the account can't read, and gives back `line`, its line, for the account to print. */
    unread(line) {
        this.#facts = withUnread(line, this.#facts);
        return line;
    }
    /** Records a source the account couldn't read whole, and gives back `line`, its line, for the account to print. */
    incomplete(line) {
        this.#facts = withIncomplete(line, this.#facts);
        return line;
    }
    /**
     * The records a tool-output reader read, after recording each record it couldn't read as unread, its line, `UNREAD`
     * and `subject` before the reader's own words, added to `lines` for the account to print.
     */
    records(read, subject, lines) {
        return this.readWhole(read, subject, lines).records;
    }
    /**
     * What a tool-output reader read, whole but for the entries it couldn't read, for a reader whose result holds more than
     * its records: each such entry is recorded as unread, its line, `UNREAD` and `subject` before the reader's own words as
     * an account can show them (`displayed`), added to `lines` for the account to print, and the rest of the result comes
     * back without them, so no account can count or fold them into another reason, with `complete`, whether there was
     * none: a caller that must not build on a reading in part stops on it.
     */
    readWhole(read, subject, lines) {
        const { unread, ...rest } = read;
        for (const entry of unread)
            lines.push(this.unread(`UNREAD     ${subject}: ${displayed(entry)}`));
        return { ...rest, complete: unread.length === 0 };
    }
    /**
     * Says that the obligation source read all of the source `name` and found nothing in it to check. Only that source
     * calls it, after reading everything: a read that fails records the source as incomplete instead. A source the account
     * wasn't given is a problem, and the line naming it comes back for the account to print.
     */
    nothingToCheck(name) {
        const line = unknownLine(name);
        const known = this.#facts.sources.includes(name);
        this.#facts = withNothingToCheck(name, this.#facts, line);
        return known ? undefined : line;
    }
    /**
     * The lines the verdict adds after the account's own, ending with its last line, and whether the account holds: a
     * line for a missing set of sources, each source not accounted for, each obligation no evidence of its kind and key
     * covers, and each piece of evidence that covers no obligation, then `trust account: justified` only when the ledger
     * has no problem at all, else how many. An account compared with a trust list (`against`, the list's file, as Verus's
     * earlier layout keeps one) ends `trust account: matches <file>` where it holds, else `trust account: DIFFERS from <file>`.
     */
    verdict(against) {
        const facts = this.#facts;
        const lines = [];
        if (facts.sources.length === 0)
            lines.push("EMPTY      the account was given nothing to check: an account with no source proves nothing");
        for (const name of facts.sources)
            if (!accountedFor(name, facts.obligations, facts.empty))
                lines.push(`SKIPPED    ${name}: no obligation was enumerated from it, and nothing says it holds none`);
        for (const fact of facts.obligations)
            if (!hasMatch(fact, facts.evidence))
                lines.push(uncoveredLine(fact));
        for (const fact of facts.evidence)
            if (!hasMatch(fact, facts.obligations))
                lines.push(strayLine(fact));
        const holds = justified(facts);
        if (against !== undefined)
            lines.push(holds ? `trust account: matches ${printedPath(against)}` : `trust account: DIFFERS from ${printedPath(against)}`);
        else
            lines.push(holds ? justifiedLine : `trust account: ${problemCount(facts)} problem(s): read the lines above`);
        return { lines, justified: holds };
    }
}
return { justifiedLine, TrustLedger };
})();

// protocol-rules.ts
const module_mcp_protocol_rules = (() => {
/** The decisions `pdd-kit mcp` makes on plain values, kept apart from its I/O so that they are proved. */
/** The protocol version initialize answers with: `requested` when `versions` holds it, else `versions[0]`, the newest. */
function negotiateVersion(versions, requested) {
    //@ requires versions.length > 0
    // The version rule returns the client's protocol version when the server speaks it, and the server's newest version otherwise
    //@ ensures exists(i: nat, i < versions.length && versions[i] === requested) ==> \result === requested
    //@ ensures !exists(i: nat, i < versions.length && versions[i] === requested) ==> \result === versions[0]
    //@ ensures exists(i: nat, i < versions.length && versions[i] === \result)
    if (versions.includes(requested))
        return requested;
    return versions[0];
}
/**
 * Whether a folder counts as a root folder or inside it, read from `relativePath`, what `path.relative(root, folder)`
 * gives, and whether that is absolute. A relative path whose first segment is `..` is outside, with `/` or `\` ending
 * the segment; a folder named `..cache` is a folder like any other.
 */
function insideFolder(relativePath, isAbsolute) {
    // The roots rule counts a path as inside a root only when its path relative to that root is empty, or is relative and its first segment, up to the first / or \, isn't ..
    //@ ensures \result ==> (relativePath === "" || (!isAbsolute && relativePath !== ".." && relativePath.indexOf("../") !== 0 && relativePath.indexOf("..\\") !== 0))
    //@ ensures (relativePath === "" || (!isAbsolute && relativePath !== ".." && relativePath.indexOf("../") !== 0 && relativePath.indexOf("..\\") !== 0)) ==> \result
    const start = relativePath.slice(0, 3);
    return relativePath === "" || (!isAbsolute && relativePath !== ".." && start !== "../" && start !== "..\\");
}
return { negotiateVersion, insideFolder };
})();

// path-rules.ts
const module_path_rules = (() => {
/** The first `n` characters of `text`, each `separator` among them written as `/`. */
//@ pure
function slashedPrefix(text, separator, n) {
    //@ type n nat
    //@ decreases n
    if (n === 0)
        return "";
    const char = text.slice(n - 1, n);
    return slashedPrefix(text, separator, n - 1) + (char === separator ? "/" : char);
}
/**
 * A path as a repository shows it, read from `relativePath`, what `path.relative(folder, path)` gives, whether that is
 * absolute, and the separator the system writes between names, `/` or `\` as `path.sep` gives it: `.` for the folder
 * itself, undefined for a path outside it, and otherwise the same names with `/` between them. A path is outside when it
 * is absolute, or its first name, up to the system's separator, is `..`. On POSIX a backslash is part of a name, so a
 * file named `..\a.c` is inside and keeps its key. Whether a write may leave a folder is a different question, which the
 * folder rule answers.
 * The proof reads strings as Unicode characters and Node as UTF-16 code units; they agree on well-formed strings with
 * either separator.
 */
function fromRelative(relativePath, isAbsolute, separator) {
    //@ type at nat
    //@ requires separator === "/" || separator === "\\"
    // A path as a repository shows it is . for the folder itself, nothing for a path that is absolute or whose first name up to the system's separator is .., and otherwise its names with / for the separator
    //@ ensures relativePath === "" ==> \result === "."
    //@ ensures relativePath !== "" && (isAbsolute || relativePath === ".." || relativePath.slice(0, 3) === ".." + separator) ==> \result === undefined
    //@ ensures relativePath !== "" && !isAbsolute && relativePath !== ".." && relativePath.slice(0, 3) !== ".." + separator ==> \result === slashedPrefix(relativePath, separator, relativePath.length)
    if (relativePath === "")
        return ".";
    if (isAbsolute || relativePath === ".." || relativePath.slice(0, 3) === ".." + separator)
        return undefined;
    let shown = "";
    let at = 0;
    while (at < relativePath.length) {
        //@ invariant at <= relativePath.length
        //@ invariant shown === slashedPrefix(relativePath, separator, at)
        //@ decreases relativePath.length - at
        const char = relativePath.slice(at, at + 1);
        shown = shown + (char === separator ? "/" : char);
        at = at + 1;
    }
    return shown;
}
// pdd_spot: the folder itself shows as ".".
//@ ensures \result === "."
function spotFolderItself() {
    return fromRelative("", false, "/");
}
// pdd_spot: a path inside the folder keeps its names, already joined by "/".
//@ ensures \result === "src/a.ts"
function spotPosixPath() {
    return fromRelative("src/a.ts", false, "/");
}
// pdd_spot: Windows' separator becomes "/".
//@ ensures \result === "src/a.ts"
function spotWindowsSeparator() {
    return fromRelative("src\\a.ts", false, "\\");
}
// pdd_spot: a name that merely starts with two dots, such as ..cache, is inside.
//@ ensures \result === "..cache/a"
function spotDotDotNameInside() {
    return fromRelative("..cache/a", false, "/");
}
// pdd_spot: a path whose first segment is .. is outside.
//@ ensures \result === undefined
function spotParentOutside() {
    return fromRelative("../a.ts", false, "/");
}
// pdd_spot: .. itself is outside.
//@ ensures \result === undefined
function spotParentItselfOutside() {
    return fromRelative("..", false, "/");
}
// pdd_spot: an absolute path, such as one on another drive, is outside.
//@ ensures \result === undefined
function spotAbsoluteOutside() {
    return fromRelative("D:\\a", true, "\\");
}
// pdd_spot: on POSIX, a backslash is part of a name, so a file whose name starts with ..\ is inside and keeps its name.
//@ ensures \result === "..\\a.c"
function spotBackslashNameOnPosix() {
    return fromRelative("..\\a.c", false, "/");
}
// pdd_spot: on Windows, a first name .. ended by \ is outside.
//@ ensures \result === undefined
function spotBackslashParentOnWindows() {
    return fromRelative("..\\a.c", false, "\\");
}
return { slashedPrefix, fromRelative, spotFolderItself, spotPosixPath, spotWindowsSeparator, spotDotDotNameInside, spotParentOutside, spotParentItselfOutside, spotAbsoluteOutside, spotBackslashNameOnPosix, spotBackslashParentOnWindows };
})();

// repository-paths.ts
const module_workflows_lib_repository_paths = (() => {
const { realpathSync } = node_fs;
const { isAbsolute, relative, resolve, sep } = node_path;
const { fromRelative } = module_path_rules;
const { printedPath } = module_workflows_lib_printed_path;
/**
 * Paths as a repository names them, for comparing and showing them alike on every system: the real path of a file,
 * and its path from the repository's real top with `/` between names. The trust accounts and the spec-quality gate
 * read paths through these, so a link, a name in another case, or a Windows 8.3 short name is one file to them. It
 * imports only Node's own modules, the pure path rules and printed-path.ts, since the committed trust gate carries it.
 */
/**
 * Where `path` really is, named as its file system names it: every link followed, and each name as its folder holds it.
 * On a file system that compares names without case (macOS's APFS as it comes, Windows) or that knows Windows' 8.3
 * short names, every spelling of one file gives the same path, which a comparison for trust or containment needs:
 * Node's realpathSync keeps the spelling it was given. Where the system's own lookup fails, Node's is used, and a path
 * neither resolves throws, as realpathSync does. With `systemOnly`, only the system's own lookup is asked, and its error
 * is thrown: for a link whose end must be where the file system says it is, never where Node's reading of its parts,
 * which can settle a `..` before the folder before it is known, would put it.
 */
function realPathAsStored(path, systemOnly = false) {
    try {
        return realpathSync.native(path);
    }
    catch (error) {
        if (systemOnly)
            throw error;
        return realpathSync(path);
    }
}
/**
 * `path` as the repository at `root` names it: from the repository's real top to `path`'s real path, each name as its
 * folder holds it, with `/` between names on every system. Undefined when either real path can't be read or `path`
 * is outside: the path between them is absolute, or its first name, up to the system's separator, is `..`. On POSIX a
 * backslash is part of a name, so a file named `..\a.c` keeps its repository path. Every spelling of one file (through
 * a link, in another case on a case-blind file system, or by its Windows 8.3 short name) gives one repository path, so
 * a trust account compares and shows them alike.
 */
function repositoryPath(root, path) {
    let from;
    try {
        from = relative(realPathAsStored(root), realPathAsStored(path));
    }
    catch {
        return undefined;
    }
    return fromRelative(from, isAbsolute(from), sep);
}
/**
 * `path` from `root` as written, no link followed, with `/` between names on every system; the path as given when it is
 * outside `root`, as repositoryPath counts it. A tool that must not act through a link (mutate writes only to a file
 * reached through none) names files by this, never by their real path, which would name the link's target instead.
 */
function pathFrom(root, path) {
    const from = relative(resolve(root), resolve(path));
    return (fromRelative(from, isAbsolute(from), sep) ?? path);
}
/**
 * How a trust account names `path` in what it prints: its repository path; else, for a path that isn't there to
 * resolve, its path from `root` as written. Either is printed as printedPath gives it.
 */
const shownPath = (root, path) => printedPath(repositoryPath(root, path) ?? pathFrom(root, path));
return { realPathAsStored, repositoryPath, pathFrom, shownPath };
})();

// link-walk.ts
const module_backends_link_walk = (() => {
const { lstatSync } = node_fs;
const { dirname, resolve } = node_path;
const { printedPath } = module_workflows_lib_printed_path;
/**
 * The one walk pdd-kit makes below a folder that a tool writes by path itself, before its own use there by path. It
 * imports only Node's own modules and printed-path.ts, since the committed trust gates carry it.
 */
/**
 * The first symbolic link below `from` on the way to `path`, which is inside it, `path` included, or nothing: each part
 * is read with `lstat`, synchronously, so a handler of the process's exit can ask too. It is a check before a use by
 * path, for a folder a tool writes by path itself (Cargo's target, git's own folder, a TMPDIR), where folder handles
 * would contain pdd-kit's writes and none of the tool's; changing the folder between the check and the use needs the
 * right to write in it, which the person's own folder only they have.
 */
function linkBelow(from, path) {
    // Each folder from `from` down to `path`, found by walking up from `path`: no part of the path is cut out by hand.
    const chain = [];
    for (let at = resolve(path); at !== resolve(from); at = dirname(at)) {
        if (dirname(at) === at) {
            throw new Error(`${printedPath(path)} isn't below ${printedPath(from)}, so no link on the way to it could be ruled out.`);
        }
        chain.unshift(at);
    }
    for (const at of chain) {
        let found;
        try {
            found = lstatSync(at);
        }
        catch (error) {
            // Only a part that isn't there ends the walk: nothing below it is there either. Any other failure, such as a
            // folder that can't be read, rules nothing out, and stops the caller.
            if (error.code === "ENOENT")
                return undefined;
            throw error;
        }
        if (found.isSymbolicLink())
            return at;
    }
    return undefined;
}
return { linkBelow };
})();

// tools-home.ts
const module_backends_tools_home = (() => {
const { homedir } = node_os;
const { join } = node_path;
/**
 * Where pdd-kit keeps the backends' tools it installs, one folder per tool and version, shared by every project and run
 * on the machine: PDD_KIT_TOOLS_HOME, else ~/.pdd-kit/tools. It imports only Node's own modules, since the committed
 * trust gate finds the pinned lsc there too.
 */
const toolsHome = (env = process.env) => env.PDD_KIT_TOOLS_HOME?.trim() || join(homedir(), ".pdd-kit", "tools");
return { toolsHome };
})();

// windows-folder.ts
const module_backends_windows_folder = (() => {
const { win32 } = node_path;
/**
 * Where Windows' own programs are. It imports only Node's own modules, since the committed Verus gate carries it.
 */
/**
 * Windows' own programs' folder, `System32` in SystemRoot as `env` names it, in any spelling of its name; undefined
 * when SystemRoot isn't an absolute folder on a drive letter, `X:\…`: a UNC path (`\\server\share`), a device or
 * namespace path (`\\?\`, `\\.\`), a relative one, one with a `.` or `..` part or a `/`, and one holding `;` or `"`,
 * which PATH would read as more than one folder, are never it. pdd-kit takes it from the caller's own environment, as
 * it takes PATH: whoever can set it already runs programs as the caller. Every pdd-kit start of a Windows program finds
 * the folder here.
 */
function windowsFolder(env) {
    const name = Object.keys(env).filter(key => key.toUpperCase() === "SYSTEMROOT").sort()[0];
    const root = name === undefined ? undefined : env[name];
    if (root === undefined || !/^[A-Za-z]:\\[^\\]/.test(root) || /[;"/]/.test(root))
        return undefined;
    // Windows' own reading of the path takes out each `.` and `..` part and each doubled `\`: one it changes had them.
    if (win32.normalize(root) !== root)
        return undefined;
    return win32.join(root, "System32");
}
return { windowsFolder };
})();

// windows-acl.ts
const module_readers_windows_acl = (() => {
const { printedText } = module_workflows_lib_printed_path;
/**
 * Readers of what Windows prints about this user and folders' access lists: `whoami /user /fo csv /nh`, and the lines
 * the Verus account's PowerShell prints from .NET's own read of each folder's security descriptor, each account named
 * by its full SID and each right by its number, never an alias or a name, so they read alike in every language. They
 * import only printed-path.ts, which imports nothing, since the committed Verus gate carries them.
 */
/** A SID as Windows writes it in full: `S-1-` and its authority and parts. */
const sidPattern = "S-1-[0-9]+(?:-[0-9]+)+";
/** The SID `whoami /user /fo csv /nh` prints after the user's name, one line `"<domain>\<name>","<SID>"`. */
function readWhoamiUser(output) {
    const records = [];
    const unread = [];
    for (const line of output.split(/\r?\n/).map(entry => entry.trim()).filter(Boolean)) {
        const user = new RegExp(`^"[^"]+","(${sidPattern})"$`).exec(line);
        if (user)
            records.push(user[1]);
        else
            unread.push(`"${printedText(line)}" isn't a user's name and SID`);
    }
    return { records, unread };
}
/**
 * The PowerShell that prints what readFolderAcls reads, for the folders `$env:PDD_KIT_ACL_FOLDERS` names, one a line:
 * for each, `folder <its index>`, `owner <SID>`, `protected <True|False>`, then for each entry of its access list
 * `rule <Allow|Deny> <inherited: True|False> <SID> <access mask> <propagation flags> <inheritance flags>`, all in
 * numbers and SIDs. It reads
 * each descriptor with .NET's own types, so it loads no PowerShell module, and stops at the first it can't read.
 */
const folderAclScript = [
    "$ErrorActionPreference = 'Stop'",
    "$sid = [System.Security.Principal.SecurityIdentifier]",
    "$index = 0",
    "foreach ($path in $env:PDD_KIT_ACL_FOLDERS.Split([char]10)) { "
        + "$acl = ([System.IO.DirectoryInfo]::new($path)).GetAccessControl('Owner, Access'); "
        + "'folder ' + $index; "
        + "'owner ' + $acl.GetOwner($sid).Value; "
        + "'protected ' + $acl.AreAccessRulesProtected; "
        + "foreach ($rule in $acl.GetAccessRules($true, $true, $sid)) { "
        + "'rule ' + $rule.AccessControlType + ' ' + $rule.IsInherited + ' ' + $rule.IdentityReference.Value + ' ' "
        + "+ ([int64][int]$rule.FileSystemRights -band 4294967295) + ' ' + [int]$rule.PropagationFlags + ' ' + [int]$rule.InheritanceFlags }; "
        + "$index++ }",
].join("; ");
/** The access lists of `count` folders as folderAclScript prints them; any line this can't read is in `unread`. */
function readFolderAcls(output, count) {
    const records = [];
    const unread = [];
    let at;
    const close = () => {
        if (at === undefined)
            return;
        if (at.owner === undefined || at.protected === undefined)
            unread.push(`folder ${records.length} names no owner, or doesn't say whether its access list inherits`);
        else
            records.push({ owner: at.owner, protected: at.protected, entries: at.entries });
        at = undefined;
    };
    for (const line of output.split(/\r?\n/).map(entry => entry.trim()).filter(Boolean)) {
        const folder = /^folder ([0-9]+)$/.exec(line);
        const owned = new RegExp(`^owner (${sidPattern})$`).exec(line);
        const guarded = /^protected (True|False)$/.exec(line);
        const rule = new RegExp(`^rule (Allow|Deny) (True|False) (${sidPattern}) ([0-9]+) ([0-9]+) ([0-9]+)$`).exec(line);
        if (folder) {
            close();
            if (Number(folder[1]) === records.length)
                at = { entries: [] };
            else
                unread.push(`"${printedText(line)}" isn't the next folder, ${records.length}`);
        }
        else if (at !== undefined && owned && at.owner === undefined)
            at.owner = owned[1];
        else if (at !== undefined && guarded && at.protected === undefined)
            at.protected = guarded[1] === "True";
        else if (at !== undefined && rule) {
            // PropagationFlags.InheritOnly is 2; InheritanceFlags.ContainerInherit is 1.
            at.entries.push({ allows: rule[1] === "Allow", inherited: rule[2] === "True", sid: rule[3], rights: Number(rule[4]), inheritOnly: (Number(rule[5]) & 2) !== 0, toFolders: (Number(rule[6]) & 1) !== 0, text: line });
        }
        else
            unread.push(`"${printedText(line)}" isn't a folder's owner, its protection or an entry of its access list`);
    }
    close();
    if (records.length !== count)
        unread.push(`it read ${records.length} of the ${count} folders asked`);
    return { records, unread };
}
/** SYSTEM, Administrators and TrustedInstaller, which own and may change Windows' own folders. */
const system = ["S-1-5-18", "S-1-5-32-544", "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"];
/**
 * The rights that let an account move, remove or replace what a folder holds, or the folder itself, or change who may:
 * DELETE, FILE_DELETE_CHILD, WRITE_DAC, WRITE_OWNER, MAXIMUM_ALLOWED, GENERIC_ALL and GENERIC_WRITE; and those that let it
 * turn the folder into a junction or another reparse point leading elsewhere, which changes its data and attributes:
 * FILE_WRITE_DATA (FILE_ADD_FILE, for a folder), FILE_WRITE_EA and FILE_WRITE_ATTRIBUTES.
 */
const replacing = 0x10000 | 0x40 | 0x40000 | 0x80000 | 0x2000000 | 0x10000000 | 0x40000000 | 0x2 | 0x10 | 0x100;
/**
 * Why the folder whose access list is `acl` can't be on the way to the account's builds for the user `sid`, or nothing
 * when it can: it is owned by the user or the system (SYSTEM, Administrators, TrustedInstaller), and no entry that
 * applies to the folder itself lets any other account move, remove or replace what it holds, turn it into a junction,
 * or change its access list.
 * Making a new folder in it is no such right: a folder on the way that someone else made is owned by them.
 */
function ancestorProblem(acl, sid) {
    const trusted = [sid, ...system];
    if (!trusted.includes(acl.owner))
        return `it is owned by ${acl.owner}, who can change its access list`;
    for (const entry of acl.entries) {
        if (entry.allows && !entry.inheritOnly && !trusted.includes(entry.sid) && (entry.rights & replacing) !== 0) {
            return `its access list lets ${entry.sid} move, remove or replace what it holds, turn it into a junction, or change the list: ${entry.text}`;
        }
    }
    return undefined;
}
/**
 * Why a folder made in the folder whose access list is `acl` could be moved, removed or replaced by another account
 * from the moment it is made, or nothing when it couldn't: no entry a folder made inside inherits lets an account other
 * than the user, the system or the folder's creator (CREATOR OWNER, which a made folder gives its maker) do so. The
 * account makes its folders only in such a folder, so each is safe from the moment it is made, before its own list is
 * set.
 */
function inheritanceProblem(acl, sid) {
    const trusted = [sid, ...system, "S-1-3-0"];
    for (const entry of acl.entries) {
        if (entry.allows && entry.toFolders && !trusted.includes(entry.sid) && (entry.rights & replacing) !== 0) {
            return `a folder made in it would let ${entry.sid} move, remove or replace it, or turn it into a junction, from the start: ${entry.text}`;
        }
    }
    return undefined;
}
/**
 * Why the folder whose access list is `acl` isn't the user `sid`'s alone, or nothing when it is: it is owned by the
 * user (or, for an elevated run, Administrators or SYSTEM), its access list doesn't inherit from the folder above it,
 * and every entry is an allow for the user or the system (SYSTEM, Administrators, TrustedInstaller, which Windows gives
 * a folder an elevated run makes, and which may do anything there anyway), none of them inherited.
 */
function ownerOnlyProblem(acl, sid) {
    if (![sid, "S-1-5-32-544", "S-1-5-18"].includes(acl.owner))
        return `it is owned by ${acl.owner}, not by you (${sid})`;
    if (!acl.protected)
        return "its access list inherits from the folder above it";
    if (acl.entries.length === 0)
        return "its access list grants no one access";
    for (const entry of acl.entries) {
        if (!entry.allows)
            return `its access list holds an entry of another kind than an allow: ${entry.text}`;
        if (entry.inherited)
            return `its access list holds an inherited entry: ${entry.text}`;
        if (entry.sid !== sid && !system.includes(entry.sid))
            return `its access list grants ${entry.sid} access: ${entry.text}`;
    }
    return undefined;
}
return { readWhoamiUser, folderAclScript, readFolderAcls, ancestorProblem, inheritanceProblem, ownerOnlyProblem };
})();

// macos-acl.ts
const module_readers_macos_acl = (() => {
const { printedText } = module_workflows_lib_printed_path;
/**
 * The reader of what macOS's `/bin/ls -led <folder>` prints, with LC_ALL=C: the folder's long listing, whose third
 * column is its owner, then one line for each entry of its access list, `<n>: <user|group>:<name> [inherited ]<allow|
 * deny> <right>,<right>…`. macOS's mode bits don't show an access list, so this is where its entries are read. It
 * imports only printed-path.ts, which imports nothing, since the committed Verus gate carries it.
 */
/** What `ls -led` printed for one folder, read whole: its owner and access list, and each line it can't read. */
function readMacAcl(output) {
    const lines = output.split("\n").filter(line => line !== "");
    const listing = /^d[rwxsStT-]{9}[@+]? +[0-9]+ +(\S+) +\S+ /.exec(lines[0] ?? "");
    if (listing === null)
        return { records: [], unread: [`"${printedText(lines[0] ?? "")}" isn't a folder's long listing`, ...lines.slice(1).map(line => `"${printedText(line)}" follows no listing`)] };
    const entries = [];
    const unread = [];
    for (const line of lines.slice(1)) {
        const entry = /^ *([0-9]+): ((?:user|group):\S+) (inherited )?(allow|deny) ([a-z_]+(?:,[a-z_]+)*)$/.exec(line);
        if (entry === null || Number(entry[1]) !== entries.length)
            unread.push(`"${printedText(line)}" isn't the access list's next entry, ${entries.length}`);
        else
            entries.push({ principal: entry[2], inherited: entry[3] !== undefined, allows: entry[4] === "allow", rights: entry[5].split(","), text: line.trim() });
    }
    return { records: [{ owner: listing[1], entries }], unread };
}
/**
 * The rights that let an account change what a folder holds, or the folder itself, or who may: write and append (their
 * names for a file), add_file, add_subdirectory, delete_child, delete, writesecurity and chown.
 */
const changing = ["write", "append", "add_file", "add_subdirectory", "delete_child", "delete", "writesecurity", "chown"];
/**
 * Why the folder whose access list is `acl` lets an account other than its owner change it or, as `scope` says, what is
 * made inside, or nothing when it doesn't: an allow entry that counts for anyone but the owner with a right that
 * changes a folder or file. An entry only for what is made inside (only_inherit) counts only through what inherits it;
 * a deny entry, as a home folder's "everyone deny delete", takes nothing away from the owner's guard.
 */
function macAclProblem(acl, scope = "itself") {
    for (const entry of acl.entries) {
        if (!entry.allows || entry.principal === `user:${acl.owner}`)
            continue;
        const itself = !entry.rights.includes("only_inherit");
        const toFolders = scope !== "itself" && entry.rights.includes("directory_inherit");
        const toFiles = scope === "all" && entry.rights.includes("file_inherit");
        if (!itself && !toFolders && !toFiles)
            continue;
        const granted = entry.rights.filter(right => changing.includes(right));
        if (granted.length)
            return `its access list lets ${entry.principal} ${granted.join(", ")}${itself ? "" : " in what is made inside it"} (${entry.text})`;
    }
    return undefined;
}
return { readMacAcl, macAclProblem };
})();

// account-run-rules.ts
const module_backends_verus_account_run_rules = (() => {
/**
 * The verdicts the Verus trust account reads its own cargo runs by (account.ts): whether a run ran to its end, so the
 * errors it printed can all be counted, and whether the VIR log of a run on a marked copy is the crate's, form for form.
 * account.ts runs cargo, splits a run's output into lines, reads and hashes the VIR logs, names what differs, and turns
 * each verdict into its lines and problems; those stay trusted.
 *
 * A run's output is read a line at a time, split where a regular expression's `^` and `$` split it with the m flag
 * (`\n`, `\r`, U+2028 and U+2029), and each line is classified by the character loops below, which take the place of
 * the two regular expressions cutShort used. The classifiers compare characters only with ASCII text, so Lean's
 * characters and Node's UTF-16 code units give the same answers; test/account-run-rules-domain.test.ts compares them
 * with the regular expressions they replaced, astral characters and lone surrogates included.
 *
 * Value domain: a closing count's value is read exactly in Lean and as Node's number, which is exact below 2^53. The
 * verdict only compares it with a count of the output's lines, which is below 2^53, so a larger count, rounded or not,
 * never equals it.
 */
/** The first position from `at` whose character is `c`, or the text's end. */
//@ pure
function firstFrom(s, at, c) {
    //@ type at nat
    //@ type \result nat
    //@ decreases s.length - at
    if (at >= s.length)
        return s.length;
    if (s.slice(at, at + 1) === c)
        return at;
    return firstFrom(s, at + 1, c);
}
/** The first position from `at` whose character isn't a digit 0 to 9, or the text's end. */
//@ pure
function digitsEndFrom(s, at) {
    //@ type at nat
    //@ type \result nat
    //@ decreases s.length - at
    if (at >= s.length)
        return at;
    if ("0123456789".indexOf(s.slice(at, at + 1)) < 0)
        return at;
    return digitsEndFrom(s, at + 1);
}
/** The decimal value of the digits of `s` from `from` up to `to`. */
//@ pure
function decimalFrom(s, from, to) {
    //@ type from nat
    //@ type to nat
    //@ decreases to
    if (to <= from)
        return 0;
    return decimalFrom(s, from, to - 1) * 10 + "0123456789".indexOf(s.slice(to - 1, to));
}
/** The first position from `at` whose character isn't a capital letter A to Z or a digit, or the text's end. */
//@ pure
function codesEndFrom(s, at) {
    //@ type at nat
    //@ type \result nat
    //@ decreases s.length - at
    if (at >= s.length)
        return at;
    if ("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789".indexOf(s.slice(at, at + 1)) < 0)
        return at;
    return codesEndFrom(s, at + 1);
}
/** Whether a line is an error the compiler printed, as `^error(?:\[[A-Z0-9]+\])?: ` reads one line. */
//@ pure
function errorLineReading(line) {
    if (line.slice(0, 7) === "error: ")
        return true;
    if (line.slice(0, 6) !== "error[")
        return false;
    const e = codesEndFrom(line, 6);
    return e > 6 && line.slice(e, e + 3) === "]: ";
}
/** Whether `line` ends at `at`, or goes on from there as `; N warning emitted` or `; N warnings emitted` to its end. */
//@ pure
function warningsTail(line, at) {
    //@ type at nat
    if (at === line.length)
        return true;
    if (line.slice(at, at + 2) !== "; ")
        return false;
    const w = digitsEndFrom(line, at + 2);
    if (w === at + 2 || line.slice(w, w + 8) !== " warning")
        return false;
    const e = line.slice(w + 8, w + 9) === "s" ? w + 9 : w + 8;
    return line.slice(e, line.length) === " emitted";
}
/**
 * The count a compiler's closing line gives, as `^error: could not compile `[^`]+` \([^)]*\) due to (\d+) previous
 * errors?(?:; \d+ warnings? emitted)?$` reads one line, or -1 for any other line.
 */
//@ pure
function closingValue(line) {
    if (line.slice(0, 26) !== "error: could not compile `")
        return -1;
    const a = firstFrom(line, 26, "`");
    if (a === 26 || line.slice(a, a + 3) !== "` (")
        return -1;
    const b = firstFrom(line, a + 3, ")");
    if (line.slice(b, b + 9) !== ") due to ")
        return -1;
    const d = digitsEndFrom(line, b + 9);
    if (d === b + 9 || line.slice(d, d + 15) !== " previous error")
        return -1;
    const e = line.slice(d + 15, d + 16) === "s" ? d + 16 : d + 15;
    return warningsTail(line, e) ? decimalFrom(line, b + 9, d) : -1;
}
/** The same position as firstFrom, found with a loop. */
function findFrom(s, at, c) {
    //@ type at nat
    //@ type i nat
    //@ type \result nat
    // Note: the position is the reader's, which the closing line's reading relies on.
    //@ ensures \result === firstFrom(s, at, c)
    let i = at;
    while (i < s.length && s.slice(i, i + 1) !== c) {
        //@ invariant at <= i
        //@ invariant firstFrom(s, at, c) === firstFrom(s, i, c)
        //@ decreases s.length - i
        i = i + 1;
    }
    return i < s.length ? i : s.length;
}
/** The same position as digitsEndFrom, found with a loop. */
function digitsEnd(s, at) {
    //@ type at nat
    //@ type i nat
    //@ type \result nat
    // Note: the position is the reader's, which the closing line's reading relies on.
    //@ ensures \result === digitsEndFrom(s, at)
    let i = at;
    while (i < s.length && "0123456789".indexOf(s.slice(i, i + 1)) >= 0) {
        //@ invariant at <= i
        //@ invariant digitsEndFrom(s, at) === digitsEndFrom(s, i)
        //@ decreases s.length - i
        i = i + 1;
    }
    return i;
}
/** The same value as decimalFrom, read with a loop. */
function decimal(s, from, to) {
    //@ type from nat
    //@ type to nat
    //@ type i nat
    // Note: the value is the reader's, which the closing line's reading relies on.
    //@ ensures \result === decimalFrom(s, from, to)
    if (to <= from)
        return 0;
    let value = 0;
    let i = from;
    while (i < to) {
        //@ invariant from <= i && i <= to
        //@ invariant value === decimalFrom(s, from, i)
        //@ decreases to - i
        value = value * 10 + "0123456789".indexOf(s.slice(i, i + 1));
        i = i + 1;
    }
    return value;
}
/** The same answer as warningsTail, read with the loops. */
function endsWithWarnings(line, at) {
    //@ type at nat
    // Note: the answer is the reader's, which the closing line's reading relies on.
    //@ ensures \result === warningsTail(line, at)
    if (at === line.length)
        return true;
    if (line.slice(at, at + 2) !== "; ")
        return false;
    const w = digitsEnd(line, at + 2);
    if (w === at + 2 || line.slice(w, w + 8) !== " warning")
        return false;
    const e = line.slice(w + 8, w + 9) === "s" ? w + 9 : w + 8;
    return line.slice(e, line.length) === " emitted";
}
/** The count a compiler's closing line gives, or -1 for any other line, read with the loops. */
function closingCount(line) {
    // A line is the compiler's closing count exactly when it reads error: could not compile, a name in backquotes, a target in parentheses, then due to N previous errors, maybe with warnings, and no more
    //@ ensures \result === closingValue(line)
    if (line.slice(0, 26) !== "error: could not compile `")
        return -1;
    const a = findFrom(line, 26, "`");
    if (a === 26 || line.slice(a, a + 3) !== "` (")
        return -1;
    const b = findFrom(line, a + 3, ")");
    if (line.slice(b, b + 9) !== ") due to ")
        return -1;
    const d = digitsEnd(line, b + 9);
    if (d === b + 9 || line.slice(d, d + 15) !== " previous error")
        return -1;
    const e = line.slice(d + 15, d + 16) === "s" ? d + 16 : d + 15;
    return endsWithWarnings(line, e) ? decimal(line, b + 9, d) : -1;
}
/** The same position as codesEndFrom, found with a loop. */
function codesEnd(s, at) {
    //@ type at nat
    //@ type i nat
    //@ type \result nat
    // Note: the position is the reader's, which the error line's reading relies on.
    //@ ensures \result === codesEndFrom(s, at)
    let i = at;
    while (i < s.length && "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789".indexOf(s.slice(i, i + 1)) >= 0) {
        //@ invariant at <= i
        //@ invariant codesEndFrom(s, at) === codesEndFrom(s, i)
        //@ decreases s.length - i
        i = i + 1;
    }
    return i;
}
/** Whether `line` is an error the compiler printed: it starts `error: `, or `error[`, a code, then `]: `. */
function isErrorLine(line) {
    // A line is an error the compiler printed exactly when it starts with error, maybe a code of capital letters and digits in brackets, then a colon and a space
    //@ ensures \result === errorLineReading(line)
    if (line.slice(0, 7) === "error: ")
        return true;
    if (line.slice(0, 6) !== "error[")
        return false;
    const e = codesEnd(line, 6);
    return e > 6 && line.slice(e, e + 3) === "]: ";
}
/**
 * Why a cargo run didn't run to its end, or 0 when it did: 1 it couldn't be run (`couldRun` false), 2 it was stopped at
 * its deadline, 3 by a signal, 4 the runner cut its output short, 5 it exited otherwise than 0 without the compiler's
 * one closing count of exactly the errors it printed. `closings` are the closing lines' counts, and `errorLines` how many
 * lines are errors, the closing lines among them.
 */
function runCut(couldRun, timedOut, signalled, truncated, exitCode, closings, errorLines) {
    // A Verus account counts a cargo run only when it ran, wasn't stopped, kept all its output, and exited 0 or with the compiler's one closing count of exactly the errors it printed
    //@ ensures \result === 0 <==> (couldRun && !timedOut && !signalled && !truncated && (exitCode === 0 || (closings.length === 1 && closings[0] === errorLines - 1)))
    // Note: each reason a run is cut short has its own number, in this order.
    //@ ensures !couldRun ==> \result === 1
    //@ ensures couldRun && timedOut ==> \result === 2
    //@ ensures couldRun && !timedOut && signalled ==> \result === 3
    //@ ensures couldRun && !timedOut && !signalled && truncated ==> \result === 4
    //@ ensures \result === 0 || \result === 1 || \result === 2 || \result === 3 || \result === 4 || \result === 5
    if (!couldRun)
        return 1;
    if (timedOut)
        return 2;
    if (signalled)
        return 3;
    if (truncated)
        return 4;
    if (exitCode === 0)
        return 0;
    return closings.length === 1 && closings[0] === errorLines - 1 ? 0 : 5;
}
/**
 * How the forms of a VIR log differ from another's, by their digests in order: -1 first when the two hold different
 * numbers of forms, then each place both hold whose digests differ, in order, four entries at most.
 */
function driftOf(before, after) {
    //@ type at nat
    // Two VIR logs read as the same crate's exactly when they hold the same number of forms, with the same digests in order
    //@ ensures \result.length === 0 <==> (before.length === after.length && forall(k: nat, k < before.length ==> before[k] === after[k]))
    // A log that drifted is reported by four differences at most: the numbers of forms first when they differ, then each form whose digest differs, in order, none left out before the fourth
    //@ ensures \result.length <= 4
    //@ ensures (before.length !== after.length) <==> (\result.length > 0 && \result[0] === -1)
    //@ ensures forall(j: nat, j < \result.length && \result[j] !== -1 ==> 0 <= \result[j] && \result[j] < before.length && \result[j] < after.length && before[\result[j]] !== after[\result[j]])
    //@ ensures forall(j: nat, j + 1 < \result.length ==> \result[j] < \result[j + 1])
    //@ ensures \result.length < 4 ==> forall(k: nat, k < before.length && k < after.length && before[k] !== after[k] ==> \result.includes(k))
    const drift = [];
    const counts = -1;
    if (before.length !== after.length)
        drift.push(counts);
    let at = 0;
    while (at < before.length && at < after.length && drift.length < 4) {
        //@ invariant at <= before.length && at <= after.length
        //@ invariant drift.length <= 4
        //@ invariant (before.length !== after.length) <==> (drift.length > 0 && drift[0] === -1)
        //@ invariant forall(j: nat, j < drift.length && drift[j] !== -1 ==> 0 <= drift[j] && drift[j] < at && before[drift[j]] !== after[drift[j]])
        //@ invariant forall(j: nat, j + 1 < drift.length ==> drift[j] < drift[j + 1])
        //@ invariant drift.length < 4 ==> forall(k: nat, k < at && before[k] !== after[k] ==> drift.includes(k))
        //@ invariant drift.length === 0 ==> forall(k: nat, k < at ==> before[k] === after[k])
        //@ decreases before.length - at
        if (before[at] !== after[at])
            drift.push(at);
        at = at + 1;
    }
    return drift;
}
// The spot functions sit here, beside the readers their contracts name; account-run-rules.test.ts holds each refuted twin.
// pdd_spot: the compiler's closing line for one error gives 1.
//@ ensures \result === 1
function spotClosingOneError() {
    return closingCount("error: could not compile `demo` (lib) due to 1 previous error");
}
// pdd_spot: a closing line with its warnings gives its count of errors, not of warnings.
//@ ensures \result === 12
function spotClosingWithWarnings() {
    return closingCount("error: could not compile `demo` (lib test) due to 12 previous errors; 3 warnings emitted");
}
// pdd_spot: one warning, without an s, still ends a closing line.
//@ ensures \result === 2
function spotClosingOneWarning() {
    return closingCount("error: could not compile `demo` (bin \"demo\") due to 2 previous errors; 1 warning emitted");
}
// pdd_spot: a count with a leading zero is read as its value.
//@ ensures \result === 2
function spotClosingLeadingZero() {
    return closingCount("error: could not compile `demo` (lib) due to 02 previous errors");
}
// pdd_spot: anything after the closing line's last word makes it no closing line.
//@ ensures \result === -1
function spotClosingTrailingText() {
    return closingCount("error: could not compile `demo` (lib) due to 2 previous errors.");
}
// pdd_spot: a crate with no name makes no closing line.
//@ ensures \result === -1
function spotClosingNoName() {
    return closingCount("error: could not compile `` (lib) due to 1 previous error");
}
// pdd_spot: a closing line with no count is no closing line.
//@ ensures \result === -1
function spotClosingNoCount() {
    return closingCount("error: could not compile `demo` (lib) due to previous error");
}
// pdd_spot: a plain error line is an error.
//@ ensures \result === true
function spotErrorPlain() {
    return isErrorLine("error: mismatched types");
}
// pdd_spot: an error line with a code in brackets is an error.
//@ ensures \result === true
function spotErrorCode() {
    return isErrorLine("error[E0308]: mismatched types");
}
// pdd_spot: an empty code, a lowercase code, a warning and an indented error are no errors.
//@ ensures \result === false
function spotNotErrors() {
    return isErrorLine("error[]: x") || isErrorLine("error[e0308]: x") || isErrorLine("warning: unused variable") || isErrorLine(" error: x");
}
// pdd_spot: a run that exited 0 ran to its end.
//@ ensures \result === 0
function spotRunExitZero() {
    return runCut(true, false, false, false, 0, [], 0);
}
// pdd_spot: a run that exited 101 with one closing count of its two errors ran to its end.
//@ ensures \result === 0
function spotRunCounted() {
    return runCut(true, false, false, false, 101, [2], 3);
}
// pdd_spot: a closing count of more errors than it printed means it may not have run to its end.
//@ ensures \result === 5
function spotRunCountShort() {
    return runCut(true, false, false, false, 101, [2], 2);
}
// pdd_spot: two closing counts mean it may not have run to its end.
//@ ensures \result === 5
function spotRunTwoClosings() {
    return runCut(true, false, false, false, 101, [1, 1], 4);
}
// pdd_spot: an exit without a closing count means it may not have run to its end.
//@ ensures \result === 5
function spotRunNoClosing() {
    return runCut(true, false, false, false, 1, [], 1);
}
// pdd_spot: a run whose output the runner cut short is cut short, even when it exited 0.
//@ ensures \result === 4
function spotRunTruncated() {
    return runCut(true, false, false, true, 0, [], 0);
}
// pdd_spot: a run a signal stopped is cut short.
//@ ensures \result === 3
function spotRunSignalled() {
    const noExit = -1;
    return runCut(true, false, true, false, noExit, [], 0);
}
// pdd_spot: a run stopped at its deadline is cut short, ahead of anything else.
//@ ensures \result === 2
function spotRunDeadline() {
    return runCut(true, true, true, true, 0, [], 0);
}
// pdd_spot: a run that couldn't start is cut short, ahead of anything else.
//@ ensures \result === 1
function spotRunCouldNot() {
    return runCut(false, true, true, true, 0, [], 0);
}
// pdd_spot: two logs with the same digests in order haven't drifted.
//@ ensures \result === 0
function spotDriftSame() {
    const drift = driftOf(["a", "b"], ["a", "b"]);
    return drift.length;
}
// pdd_spot: logs of different numbers of forms have drifted, and say so first.
//@ ensures \result === true
function spotDriftCount() {
    const drift = driftOf(["a"], ["a", "b"]);
    return drift.length > 0 && drift[0] === -1;
}
// pdd_spot: the one form whose digest differs is named, by its place.
//@ ensures \result === true
function spotDriftForm() {
    const drift = driftOf(["a", "b", "c"], ["a", "x", "c"]);
    return drift.length === 1 && drift[0] === 1;
}
return { firstFrom, digitsEndFrom, decimalFrom, codesEndFrom, errorLineReading, warningsTail, closingValue, findFrom, digitsEnd, decimal, endsWithWarnings, closingCount, codesEnd, isErrorLine, runCut, driftOf, spotClosingOneError, spotClosingWithWarnings, spotClosingOneWarning, spotClosingLeadingZero, spotClosingTrailingText, spotClosingNoName, spotClosingNoCount, spotErrorPlain, spotErrorCode, spotNotErrors, spotRunExitZero, spotRunCounted, spotRunCountShort, spotRunTwoClosings, spotRunNoClosing, spotRunTruncated, spotRunSignalled, spotRunDeadline, spotRunCouldNot, spotDriftSame, spotDriftCount, spotDriftForm };
})();

// account-folder-rules.ts
const module_backends_verus_account_folder_rules = (() => {
/**
 * The verdict account.ts's folderProblem gives a folder on the way to the Verus account's builds, from what lstat and
 * process.getuid say of it, kept apart from them so that it is proved: the folder must be a folder itself, not a link;
 * and, where the system has owners and modes, one the account builds in must be this user's and private to them, and
 * one on the way this user's or root's and writable by no one else unless it is sticky. account.ts reads the folder,
 * words each refusal, and on macOS reads its access list after a folder passes here (macAccessListProblem).
 *
 * Value domain: whole numbers from 0. A mode is the folder's permission bits, 0 to 0o7777 (account.ts passes the
 * stat's mode & 0o7777), and the rules read its bits with %, which JavaScript and Lean compute alike on whole
 * numbers from 0; test/account-folder-rules-domain.test.ts checks every mode against the bit masks account.ts
 * tested, and the verdict against the code it replaces.
 */
/**
 * Why the folder can't be on the way to the account's builds, by the first fact that fails, or 0 when it can: 1 it
 * isn't a folder of its own (it isn't there, is a link, or isn't a folder); for one the account builds in (`own`), 2 it
 * belongs to another user, 3 its mode & 0o777 isn't 0o700; for one on the way, 4 it belongs to a user other than this
 * one and root, 5 its group or anyone may write in it (mode & 0o022) and it isn't sticky (mode & 0o1000). `there` is
 * whether lstat found it, `hasUid` the system has owners (process.getuid), `uid` this user's, `folderUid` and `mode` the folder's.
 */
function folderVerdict(there, isLink, isDirectory, folderUid, hasUid, uid, mode, own) {
    //@ requires mode >= 0
    // A folder that isn't there, is a link or isn't a folder is never on the way to the account's builds
    //@ ensures !(there && !isLink && isDirectory) ==> \result === 1
    // Where the system has no owners and modes, a folder of its own passes on them
    //@ ensures there && !isLink && isDirectory && !hasUid ==> \result === 0
    // A folder the account builds in passes only when it is this user's and its mode & 0o777 is exactly 0o700
    //@ ensures there && !isLink && isDirectory && hasUid && own ==> (\result === 0 <==> (folderUid === uid && mode % 512 === 448))
    //@ ensures there && !isLink && isDirectory && hasUid && own && folderUid !== uid ==> \result === 2
    //@ ensures there && !isLink && isDirectory && hasUid && own && folderUid === uid && mode % 512 !== 448 ==> \result === 3
    // A folder on the way passes only when it is this user's or root's, and its group or anyone may write in it only when it is sticky
    //@ ensures there && !isLink && isDirectory && hasUid && !own ==> (\result === 0 <==> ((folderUid === uid || folderUid === 0) && !((mode % 32 >= 16 || mode % 4 >= 2) && mode % 1024 < 512)))
    //@ ensures there && !isLink && isDirectory && hasUid && !own && folderUid !== uid && folderUid !== 0 ==> \result === 4
    //@ ensures there && !isLink && isDirectory && hasUid && !own && (folderUid === uid || folderUid === 0) && (mode % 32 >= 16 || mode % 4 >= 2) && mode % 1024 < 512 ==> \result === 5
    if (!there || isLink || !isDirectory)
        return 1;
    if (!hasUid)
        return 0;
    if (own) {
        if (folderUid !== uid)
            return 2;
        if (mode % 512 !== 448)
            return 3;
        return 0;
    }
    if (folderUid !== uid && folderUid !== 0)
        return 4;
    const othersWrite = mode % 32 >= 16 || mode % 4 >= 2;
    const sticky = mode % 1024 >= 512;
    if (othersWrite && !sticky)
        return 5;
    return 0;
}
/**
 * The folders privateChain looks at, in the order it looks at them, from `folders`, each leaf's folders from the file
 * system's root down to the leaf (as account.ts reads them with resolve and dirname), one leaf's after another's, and
 * `starts`, which says where each leaf's folders start, at its root, the first folder's included: every folder, each
 * once, where it is first seen.
 */
function chainOf(folders, starts) {
    //@ type i nat
    //@ requires folders.length === starts.length && (starts.length === 0 || starts[0])
    // The chain holds every folder on the leaves' paths and nothing else, each once
    //@ ensures forall(x: nat, x < folders.length ==> exists(k: nat, k < \result.length && \result[k] === folders[x]))
    //@ ensures forall(k: nat, k < \result.length ==> exists(x: nat, x < folders.length && \result[k] === folders[x]))
    //@ ensures forall(a: nat, a < \result.length ==> forall(b: nat, a < b && b < \result.length ==> \result[a] !== \result[b]))
    // A folder comes after the folder above it on the path it is first seen on, so every folder above it is looked at first
    //@ ensures forall(k: nat, k < \result.length ==> exists(x: nat, x < folders.length && x < starts.length && \result[k] === folders[x] && (starts[x] || exists(y: nat, y + 1 === x && exists(m: nat, m < k && \result[m] === folders[y])))))
    const chain = [];
    let i = 0;
    while (i < folders.length) {
        //@ invariant i <= folders.length
        //@ invariant forall(x: nat, x < i ==> exists(k: nat, k < chain.length && chain[k] === folders[x]))
        //@ invariant forall(k: nat, k < chain.length ==> exists(x: nat, x < i && x < starts.length && chain[k] === folders[x] && (starts[x] || exists(y: nat, y + 1 === x && exists(m: nat, m < k && chain[m] === folders[y])))))
        //@ invariant forall(a: nat, a < chain.length ==> forall(b: nat, a < b && b < chain.length ==> chain[a] !== chain[b]))
        //@ decreases folders.length - i
        const folder = folders[i];
        if (!chain.includes(folder))
            chain.push(folder);
        i = i + 1;
    }
    return chain;
}
/**
 * Whether `folder` is one of the account's own, `own` or a folder below it, as privateChain reads it: `own` itself, or
 * `own`, the system's separator `sep`, and more. A folder beside it whose name only starts like it, `own-plain`, isn't.
 */
function isMine(folder, own, sep) {
    // A folder is one of the account's own exactly when it is the account's folder or starts with that folder and the separator
    //@ ensures \result <==> (folder === own || folder.slice(0, own.length + sep.length) === own + sep)
    return folder === own || folder.slice(0, own.length + sep.length) === own + sep;
}
return { folderVerdict, chainOf, isMine };
})();

// account.ts
const module_backends_verus_account = (() => {
const { AsyncLocalStorage } = node_async_hooks;
const { spawn, spawnSync } = node_child_process;
const { createHash, randomBytes } = node_crypto;
const { accessSync, closeSync, constants, existsSync, fstatSync, lstatSync, mkdirSync, openSync, readdirSync, readFileSync, readlinkSync, readSync, statSync, writeFileSync } = node_fs;
const { cp, mkdtemp, readdir, readFile, rm, stat, writeFile } = node_fs_promises;
const { homedir, tmpdir } = node_os;
const { basename, delimiter, dirname, isAbsolute, join, relative, resolve, sep, win32 } = node_path;
const { shQuote } = module_shell_words;
const { linkBelow } = module_backends_link_walk;
const { ancestorProblem, folderAclScript, inheritanceProblem, ownerOnlyProblem, readFolderAcls, readWhoamiUser } = module_readers_windows_acl;
const { macAclProblem, readMacAcl } = module_readers_macos_acl;
const { toolsHome } = module_backends_tools_home;
const { windowsFolder } = module_backends_windows_folder;
const { asciiStandIns, fromStandIns, toStandIns } = module_backends_verus_ascii;
const { pathFrom } = module_workflows_lib_repository_paths;
const { hostPlatform, patternsOf, platformsText, systemLine, systemProgramLine } = module_backends_verus_system;
const { findUnzipLines, unzipLine } = module_backends_unzip_rules;
const { aroundIndex, deriveEntries, derivingExpansion, readHygiene, recordFreeTokens, unmarkedOffset } = module_backends_verus_derives;
const { buildScriptProblem, erasedPass, expandedItems, expansionDifferences, firstPass, functionCount, ghostNames, implSelfWritten, implsIn, implTrait, implTraitWritten, macroDefinitions, placesOf, withoutGenerics } = module_backends_verus_expand;
const { itemHeads } = module_backends_verus_expand_rules;
const { justify, listedBuildOnlyAttributes, listedBuildOnlyModules, pastAttributes, readSource, realPathAsStored, resolveFile, traitImpls, unmatchedLinking } = module_backends_verus_justify;
const { closingBracket, lineOf } = module_backends_verus_rust_text_rules;
const { closingCount, driftOf, isErrorLine, runCut } = module_backends_verus_account_run_rules;
const { chainOf, folderVerdict, isMine } = module_backends_verus_account_folder_rules;
const { attributes, maskRust, wordEndingAt } = module_backends_verus_rusttext;
const { readPrinterStops, readVerusDocuments, readVerusRun } = module_readers_verus_run;
const { crateOf, isVstdPath } = module_backends_verus_trust_list_rules;
const { compareTrust, describeTrustItems, trustItems } = module_backends_verus_trust;
const { TrustLedger } = module_trust_ledger;
const { insideFolder } = module_mcp_protocol_rules;
const { printedPath, printedTail } = module_workflows_lib_printed_path;
const { eachVirForm, fieldsOf, friendlyName, ghostPaths, ghostTraitPaths, lastRustSegment, parentPath, pathText, printNode, readImplNames, readVirLog, rustName, VirLogError } = module_backends_verus_vir;
/**
 * Verus's trust account of a crate compared with the plan's list of trusted pieces, as `pdd-kit tool verus trust` prints
 * it and as `node .github/pdd-kit/trust-gate.mjs verus`, the trust gate a project commits, runs it in CI. Both run this code: the
 * script is this module and the modules it imports, as JavaScript, so it runs with Node.js and Verus alone and decides
 * exactly as the tool does. Everything here uses Node's own modules only.
 *
 * The trust boundary: the repository's committed files and the caller's environment are untrusted; programs installed
 * under the system's and the Rust toolchain's folders are trusted; a machine whose installed programs an attacker can
 * change is out of scope. So every command the account runs gets only what it needs, never the caller's environment (see
 * accountRunner), and what the caller's environment or a committed file would hand the build that ships fails the account
 * (see buildEnvironment, buildConfigProblems). For the programs the build runs, that is one invariant: for each program
 * P it runs by name (toolchainProgram), every file any program that starts P by its name could take, both its folder and
 * itself, each where it really is with links followed, lies in the trusted folders (trustedFolders: where the real
 * toolchain resolves) and in none of the untrusted ones (the project, its repository, the temporary folder), or the
 * account fails naming P; and when none fails, the account's own commands, on a PATH of only the trusted folders, run
 * that same P. On POSIX every starter (execvp, posix_spawnp, Rust's Command, Node's child_process, a shell) takes the
 * first executable file named P on PATH, which a filesystem that ignores case (macOS's APFS as it comes) finds under a
 * name in any case: so in a folder that isn't trusted a name in any case is P's, and in a trusted one such a name is held
 * to where it really is too. On Windows Rust's Command takes `P.exe` on PATH, Node's child_process `P.com` or
 * `P.exe` in the current folder and then on PATH, cmd the same with PATHEXT's extensions, and PowerShell `P.ps1` too:
 * so every `P.<extension>` any of them may add, in the crate's folder or anywhere on PATH, is one such file.
 */
const quickTimeoutMs = 120_000;
/** How long a command's output is read once it has exited, for a process it started that may still hold its output open. */
const outputGraceMs = 1_000;
const builtKinds = ["lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"];
const lastChars = (text, length) => text.length > length ? text.slice(-length) : text;
async function cargoMetadata(crate, run, graph) {
    const result = await run(["cargo", "metadata", ...graph ? [] : ["--no-deps"], "--format-version", "1"], { cwd: crate, timeoutMs: quickTimeoutMs });
    if (result.exit_code !== 0) {
        const said = printedTail(lastChars(`${result.stderr}${result.error === undefined || result.stderr.includes(result.error) ? "" : result.error}`.trim(), 600));
        // A cargo that didn't start says nothing on stderr: the reason is the error starting it, and the fix is Rust's install.
        // One that started and was stopped by a signal has no exit code either, and no error starting it.
        if (result.error !== undefined)
            return { error: `cargo couldn't start in ${printedPath(crate)} (${said}): install Rust with rustup (the pdd-setup skill installs the toolchain Verus pins), then run this again` };
        return { error: `cargo metadata failed in ${printedPath(crate)}${result.timed_out ? ", timed out" : result.exit_code === null ? ", stopped by a signal" : ""}: ${said || `${result.exit_code === null ? "no exit code" : `exit ${result.exit_code}`}, with nothing on stderr`}` };
    }
    return { metadata: JSON.parse(result.stdout) };
}
/** The packages `cargo metadata` lists for the crate at `crate`: its own, or with `graph` every package of its build graph; and its workspace's root, where it says. */
async function cargoPackages(crate, run, graph) {
    const found = await cargoMetadata(crate, run, graph);
    return found.error !== undefined ? found : { packages: found.metadata.packages, ...found.metadata.workspace_root === undefined ? {} : { workspaceRoot: found.metadata.workspace_root } };
}
/** The facts `VirFacts` holds, read from the log of the crate `crate`: trait-impl methods of every mode, spec and proof ones among them. */
function virFacts(log, crate) {
    const methods = [];
    for (const fn of log.functions) {
        const kind = fn.kind;
        if (fn.owningModule.split("::")[0] !== crate || kind === undefined || kind.t !== "list" || kind.i[1]?.t !== "atom" || kind.i[1].s !== "TraitMethodImpl")
            continue;
        const fields = fieldsOf(kind);
        const impl = pathText(fields.get("impl_path"));
        const trait = pathText(fields.get("trait_path"));
        if (impl === undefined || trait === undefined)
            continue;
        const self = /^\(\(Typ Datatype \(Dt Path ([^\s()]+)\)/.exec(printNode(fields.get("trait_typ_args") ?? { t: "atom", s: "" }))?.[1];
        methods.push({ file: fn.span.file, line: fn.span.line, column: fn.span.column ?? 1, exec: fn.mode === "Exec", impl, trait, ...self === undefined ? {} : { self } });
    }
    return { traits: new Set([...log.traits, ...log.traitImpls.values()].map(trait => lastRustSegment(friendlyName(trait)))), types: new Set(log.datatypes.filter(entry => !entry.proxy).map(entry => friendlyName(entry.path))), methods };
}
/**
 * Offsets and lines of a text: the line an offset is on, and the offset of a line and a column counted in characters,
 * as rustc counts them, each found by a binary search over where the lines start.
 */
function lineIndex(text) {
    const starts = [0];
    for (let at = text.indexOf("\n"); at >= 0; at = text.indexOf("\n", at + 1))
        starts.push(at + 1);
    const lineOf = (offset) => {
        let low = 0;
        let high = starts.length - 1;
        while (low < high) {
            const middle = (low + high + 1) >> 1;
            if (starts[middle] <= offset)
                low = middle;
            else
                high = middle - 1;
        }
        return low + 1;
    };
    const offsetOf = (line, column) => {
        const start = starts[line - 1];
        if (start === undefined)
            return -1;
        let at = start;
        for (let characters = 1; characters < column && at < text.length && text[at] !== "\n"; characters++)
            at += text.codePointAt(at) > 0xffff ? 2 : 1;
        return at;
    };
    return { lineOf, offsetOf };
}
/**
 * The target directory the account's own builds of the crate at `crate` use: one per checkout of its project, inside
 * `CARGO_TARGET_DIR`, which the operator sets, or else in pdd-kit's own per-user state, beside the tools home:
 * `~/.pdd-kit/verus/targets/<the SHA-256 of the checkout's real path>` (see accountTargetsHome). It is never under a name
 * the checkout controls, so removing a fingerprint there (see forgetBinary) removes only pdd-kit's own build output. A
 * `build.target-dir` the checkout configures is not used: the checkout chose it. Cargo knows a path package by its
 * place in its workspace, not by its folder, so two checkouts of one project that share a target directory, as a
 * shared build cache is, share the crate's build: a build of one checkout leaves the other's crate fresh, even between
 * its `cargo clean -p` and its verification, and Verus doesn't run on it. The crates of one checkout share it, so the
 * first run there builds vstd once. It throws when that folder can't be used; trustAccount says why first (see
 * accountTargetProblem).
 */
const accountTarget = (crate, metadata) => {
    const placed = placedTarget(crate, metadata);
    if ("problem" in placed)
        throw new Error(placed.problem);
    return placed.target;
};
/** Why the account has no folder to build the crate at `crate` in, or nothing when it has one (see accountTarget). */
const accountTargetProblem = (crate, metadata) => {
    const placed = placedTarget(crate, metadata);
    return "problem" in placed ? placed.problem : undefined;
};
/** The folders, beside one another, in which the account builds and cleans for one checkout: see accountTarget. */
const accountFolders = (checkout) => [checkout, `${checkout}-plain`, `${checkout}-ascii`];
/**
 * The folder of the account's private targets, in pdd-kit's own per-user state beside the tools home:
 * `~/.pdd-kit/verus/targets`, or `<PDD_KIT_TOOLS_HOME>/../verus/targets`.
 */
const accountTargetsHome = (env = process.env) => join(dirname(toolsHome(env)), "verus", "targets");
/**
 * The file pdd-kit writes in the folder of the account's targets it made, and its text, so `pdd-kit uninstall --purge`
 * removes that folder only when pdd-kit made it (setup's uninstall.ts reads the same mark).
 */
const accountTargetsMark = { name: ".pdd-kit-verus-targets", text: "PDD Kit's Verus trust account builds here.\n" };
/**
 * Why the folder `folder`, which `found` describes, can't be on the way to the account's builds, or nothing when it
 * can: it must be a folder itself, not a link (or a junction), and, where the system has owners and modes, with `own`
 * (a folder the account builds in) this user's and private to them (mode 0700); else this user's or the system's
 * (root's), and writable by no one else, its group included, unless it is sticky, as /tmp is, where no one can move
 * another's folder. account-folder-rules.ts's folderVerdict decides; this reads the folder and words the refusal.
 */
function folderProblem(folder, found, own) {
    const fix = "remove it, so the account makes it again, or set CARGO_TARGET_DIR to a folder of your own for the account's builds";
    const uid = process.getuid?.();
    const mode = found === undefined ? 0 : found.mode & 0o7777;
    const folderUid = found?.uid ?? 0;
    const userUid = uid ?? 0;
    // stat and getuid give whole numbers; anything else is refused rather than read.
    if (!Number.isSafeInteger(folderUid) || !Number.isSafeInteger(userUid) || !Number.isSafeInteger(mode))
        return `ACCOUNT TARGET: ${printedPath(folder)}'s owner or mode isn't a whole number: ${fix}`;
    // A group can hold other users, so group write is others' write too; either needs the sticky bit. On Linux a POSIX
    // access list shows its mask as the mode's group bits, and the mask bounds every named user's and group's entry, so
    // this refuses any of them that may write too (and the 700, any that may reach one of the account's own).
    switch (folderVerdict(found !== undefined, found?.isSymbolicLink() ?? false, found?.isDirectory() ?? false, folderUid, uid !== undefined, userUid, mode, own)) {
        case 1: return `ACCOUNT TARGET: ${printedPath(folder)} isn't a folder of its own (a link, or not a folder): ${fix}`;
        case 2: return `ACCOUNT TARGET: ${printedPath(folder)} belongs to another user (uid ${found.uid}): ${fix}`;
        case 3: return `ACCOUNT TARGET: ${printedPath(folder)} has mode ${(mode & 0o777).toString(8)}, not 700, so others can reach it: ${fix}`;
        case 4: return `ACCOUNT TARGET: ${printedPath(folder)}, on the way to the account's builds, belongs to another user (uid ${found.uid}): ${fix}`;
        case 5: return `ACCOUNT TARGET: ${printedPath(folder)}, on the way to the account's builds, has mode ${(mode & 0o777).toString(8)}, which lets others write in it: make it writable by you alone (chmod go-w ${printedPath(folder)}), or ${fix}`;
    }
    if (uid === undefined)
        return undefined;
    // The account's builds make files and folders in one of its own, so on macOS what they would inherit counts too.
    return process.platform === "darwin" ? macAccessListProblem(folder, fix, own ? "all" : "itself") : undefined;
}
/** How long one of the system's own tools the account asks about a folder may run before it is taken for one that hangs. */
const systemToolTimeoutMs = 10_000;
/**
 * Runs the system's own program `program` with `args` and the environment `env` alone, stopped once it has run
 * `timeoutMs`: a tool that doesn't answer by then is a failure that says so, never a wait without end.
 */
function boundedRun(program, args, env, timeoutMs) {
    const ran = spawnSync(program, [...args], { encoding: "utf8", windowsHide: true, env, timeout: timeoutMs, killSignal: "SIGKILL" });
    if (ran.error?.code === "ETIMEDOUT")
        return { status: null, stdout: "", stderr: `${printedPath(program)} didn't answer within ${timeoutMs / 1000} seconds, so it was stopped` };
    return { status: ran.status, stdout: ran.stdout ?? "", stderr: ran.stderr || ran.error?.message || "" };
}
/** The refusal when a tool can't say whether the account's build folder `folder` is the user's alone, and why. */
const cannotTell = (why, folder) => `ACCOUNT TARGET: ${why}, so pdd-kit can't tell that the build folder ${printedPath(folder)} is yours alone, and the account, which cleans and removes there, doesn't run`;
/**
 * On macOS, whose mode bits don't show a folder's access list, why the folder `folder`'s list lets someone other than
 * its owner change it, or what `scope` says is made inside (see macAclProblem), or nothing when it doesn't: read with
 * `/bin/ls -led`, and a list that can't be read whole is a refusal.
 */
function macAccessListProblem(folder, fix, scope) {
    const ran = boundedRun("/bin/ls", ["-led", folder], { LC_ALL: "C" }, systemToolTimeoutMs);
    if (ran.status !== 0)
        return cannotTell(`/bin/ls can't list the access list of ${printedPath(folder)} (${printedTail(ran.stderr.trim().slice(0, 300))})`, folder);
    const read = readMacAcl(ran.stdout);
    if (read.unread.length || read.records.length !== 1)
        return cannotTell(`the access list of ${printedPath(folder)} can't be read (${read.unread.join("; ")})`, folder);
    const problem = macAclProblem(read.records[0], scope);
    return problem === undefined ? undefined : `ACCOUNT TARGET: ${printedPath(folder)}, on the way to the account's builds, can be changed by others: ${problem}; remove that entry (chmod -a), or ${fix}`;
}
/** Whether the Windows path `path` is the folder `folder` or inside it, by Windows' own comparison of paths. */
const insideOnWindows = (path, folder) => {
    const rest = win32.relative(folder, path);
    return insideFolder(rest, win32.isAbsolute(rest));
};
/**
 * The folder Windows loaded this process's ntdll.dll from, which is its own System32, as Node.js's report lists the
 * process's loaded libraries: the system's own answer, which no environment variable sets. Undefined where the report
 * names no ntdll.dll.
 */
let systemLoaded = null;
function loadedSystemFolder() {
    if (systemLoaded !== null)
        return systemLoaded;
    const report = process.report?.getReport();
    const libraries = Array.isArray(report?.sharedObjects) ? report.sharedObjects.filter((entry) => typeof entry === "string") : [];
    const ntdll = libraries.find(path => win32.basename(path).toLowerCase() === "ntdll.dll" && win32.isAbsolute(path));
    systemLoaded = ntdll === undefined ? undefined : win32.dirname(ntdll);
    return systemLoaded;
}
/** Whether two Windows paths name one folder, by Windows' own comparison of paths, without case. */
const sameOnWindows = (one, other) => win32.normalize(one).toLowerCase() === win32.normalize(other).toLowerCase();
/**
 * Windows' own program `name`, in `System32` as `windowsFolder` finds it in `env`, or why it isn't run: SystemRoot isn't
 * an absolute folder on a drive; that folder, or where it really is (`real`), isn't the one Windows loaded this
 * process's own libraries from (`loaded`, see loadedSystemFolder), so a SystemRoot naming another folder, or a link on
 * its way, never picks the program; or the folder or the program is inside one of `outside`, the checkout and the
 * account's own folders, whose contents the checkout or the account's builds choose.
 */
function windowsToolPath(name, env, outside, real, loaded) {
    const folder = windowsFolder(env);
    if (folder === undefined)
        return { problem: `SystemRoot isn't an absolute folder on a drive (X:\\…), so Windows' own ${name} wasn't run` };
    if (loaded === undefined)
        return { problem: `Node.js's report names no ntdll.dll Windows loaded, so pdd-kit can't tell that ${printedPath(folder)} is Windows' own folder, and Windows' own ${name} wasn't run` };
    for (const path of [folder, real(folder)]) {
        if (!sameOnWindows(path, loaded))
            return { problem: `SystemRoot's System32 is ${printedPath(path)}, but Windows loaded its own libraries from ${printedPath(loaded)}, so Windows' own ${name} wasn't run` };
    }
    const program = win32.join(folder, name);
    for (const path of [folder, real(folder), program, real(program)]) {
        const within = outside.find(place => insideOnWindows(path, place));
        if (within !== undefined)
            return { problem: `Windows' own ${name} would be ${printedPath(path)}, inside ${printedPath(within)}, which the checkout or the account's builds fill, so it wasn't run` };
    }
    return { program };
}
/**
 * Runs Windows' own program `name` (see windowsToolPath) with `args`. Its environment holds Windows' own folders and
 * `env` alone, never the rest of the caller's: no PATH and no PSModulePath, so nothing the caller names is found or
 * loaded.
 */
function windowsTool(name, args, outside, env = {}) {
    const found = windowsToolPath(name, process.env, outside, realPath, loadedSystemFolder());
    if ("problem" in found)
        return { status: null, stdout: "", stderr: found.problem };
    const { SystemRoot, SystemDrive, windir, USERPROFILE, APPDATA, LOCALAPPDATA, TEMP, TMP } = process.env;
    const own = Object.entries({ SystemRoot, SystemDrive, windir, USERPROFILE, APPDATA, LOCALAPPDATA, TEMP, TMP }).filter((entry) => entry[1] !== undefined);
    return boundedRun(found.program, args, { ...Object.fromEntries(own), LC_ALL: "C", ...env }, systemToolTimeoutMs);
}
/** This user's SID, as `whoami /user` says it, read once it is read; else why it can't be. */
let userSid = null;
function currentSid(outside) {
    if (userSid !== null)
        return userSid;
    const ran = windowsTool("whoami.exe", ["/user", "/fo", "csv", "/nh"], outside);
    if (ran.status !== 0)
        return { problem: printedTail(ran.stderr.trim().slice(0, 300)) || `whoami exited ${ran.status}` };
    const read = readWhoamiUser(ran.stdout);
    if (read.unread.length !== 0 || read.records.length !== 1)
        return { problem: read.unread.join("; ") || "it printed no SID" };
    userSid = read.records[0];
    return userSid;
}
/**
 * On Windows, why the account can't build below the folders `folders`, or nothing when it can: each folder's owner and
 * access list, read afresh through .NET in PowerShell (folderAclScript), one PowerShell for them all, must pass
 * ownerOnlyProblem for the account's own (`own`) and ancestorProblem for each on the way to them, so no other user can
 * move, remove or replace a folder on the way; and each of `parents`, a folder the account is to make one in, must pass
 * inheritanceProblem, so the folder made there is safe from the moment it is made. Each of the account's own folders this run made (`made`) is given an
 * access list that is the user's alone first, `icacls /inheritance:r /grant:r *<SID>:(OI)(CI)F`, so what is made in it
 * inherits it. A tool that doesn't answer, or a line this can't read, is a refusal.
 */
function windowsAclProblem(folders, own, made, outside, parents = new Set()) {
    if (folders.length === 0)
        return undefined;
    const fix = "the account builds only in a folder whose access list is yours alone, below folders no other user can change; remove the folder, so the account makes it again, or set CARGO_TARGET_DIR to a folder of your own";
    const sid = currentSid(outside);
    if (typeof sid !== "string")
        return cannotTell(`pdd-kit can't read your SID with whoami (${sid.problem})`, folders.at(-1));
    for (const folder of folders.filter(folder => made.has(folder) && own(folder))) {
        const set = windowsTool("icacls.exe", [folder, "/inheritance:r", "/grant:r", `*${sid}:(OI)(CI)F`], outside);
        if (set.status !== 0)
            return cannotTell(`icacls couldn't make ${printedPath(folder)} yours alone (${printedTail((set.stdout + set.stderr).trim().slice(0, 300))})`, folder);
    }
    const read = windowsTool(win32.join("WindowsPowerShell", "v1.0", "powershell.exe"), ["-NoProfile", "-NonInteractive", "-Command", folderAclScript], outside, { PDD_KIT_ACL_FOLDERS: folders.join("\n") });
    const { records, unread } = readFolderAcls(read.status === 0 ? read.stdout : "", folders.length);
    if (read.status !== 0 || unread.length) {
        return cannotTell(`the access lists of the folders on the way to ${printedPath(folders.at(-1))} can't be read (${read.status === 0 ? unread.join("; ") : printedTail(read.stderr.trim().slice(0, 300))})`, folders.at(-1));
    }
    for (const [index, folder] of folders.entries()) {
        const mine = own(folder);
        const problem = mine ? ownerOnlyProblem(records[index], sid) : ancestorProblem(records[index], sid) ?? (parents.has(folder) ? inheritanceProblem(records[index], sid) : undefined);
        if (problem !== undefined)
            return `ACCOUNT TARGET: ${printedPath(folder)} ${mine ? "isn't yours alone" : "is on the way to the account's builds, and other users can change it"}: ${problem}; ${fix}`;
    }
    return undefined;
}
/**
 * Why the account can't build in the folders `leaves`, or the folders it made on the way when it can. Every folder from
 * the file system's root down to each leaf is looked at before anything below it is made: one that is missing is made,
 * one level at a time, private to this user (mode 0700), and each must pass folderProblem, `own` from the folder `own`
 * down. On Windows, where Node.js reads no owner or mode, a link or a junction on the way is refused; every folder
 * already there is looked at, its access list included, before anything is made, and one the account is to make a
 * folder in must give a folder made there nothing another user could replace it with, read again before a folder is
 * made in one the first look didn't read so; each folder that isn't as the first look found it (not there then, made by
 * this run, even where one was there before, or put in its place) is made private when it is one of the account's own
 * and read before anything is made in it; and then every folder on the way is read again, at once (see
 * windowsAclProblem).
 */
function privateChain(leaves, own, checkout) {
    // Each leaf's folders from the file system's root down to it, one leaf's after another's, and where each leaf's start:
    // account-folder-rules.ts's chainOf takes each once, where it is first seen, so each comes after the folder above it.
    const folders = [];
    const starts = [];
    for (const leaf of leaves) {
        const path = [];
        for (let at = resolve(leaf);; at = dirname(at)) {
            path.unshift(at);
            if (dirname(at) === at)
                break;
        }
        path.forEach((folder, at) => {
            folders.push(folder);
            starts.push(at === 0);
        });
    }
    const chain = chainOf(folders, starts);
    const mine = (folder) => isMine(folder, own, sep);
    const windows = process.platform === "win32";
    // Where Windows' own tools may never be: the checkout and the account's own folders.
    const outside = [...new Set([checkout, realPath(checkout), own])];
    // On Windows, every folder already there is looked at, its access list included, before anything is made; each is
    // kept by what it is (its device and number), so one put in its place since is told from it.
    const there = new Map();
    const identity = (folder) => {
        const found = lstatSync(folder, { bigint: true, throwIfNoEntry: false });
        return found === undefined ? undefined : `${found.dev}:${found.ino}`;
    };
    // The folders whose access lists show that what a folder made in them inherits is safe.
    const parents = new Set();
    if (windows) {
        for (const folder of chain) {
            const found = lstatSync(folder, { throwIfNoEntry: false });
            if (found === undefined)
                continue;
            const problem = folderProblem(folder, found, mine(folder));
            if (problem !== undefined)
                return { problem };
            there.set(folder, identity(folder) ?? "");
        }
        // A folder the account is to make one in passes only when what a folder made there inherits is safe.
        for (const folder of chain)
            if (!there.has(folder))
                parents.add(dirname(folder));
        const problem = windowsAclProblem([...there.keys()], mine, new Set(), outside, parents);
        if (problem !== undefined)
            return { problem };
    }
    const made = new Set();
    // Whether a folder on the way wasn't as the first look found it: not there then, made by this run, or put in its place.
    let unexpected = false;
    for (const folder of chain) {
        let found = lstatSync(folder, { throwIfNoEntry: false });
        if (found === undefined) {
            // On Windows, a folder to be made in one whose inheritance the first look didn't read (one that was there then,
            // and is gone now) waits until that is read.
            if (windows && !parents.has(dirname(folder))) {
                const problem = windowsAclProblem([dirname(folder)], mine, new Set(), outside, new Set([dirname(folder)]));
                if (problem !== undefined)
                    return { problem };
                parents.add(dirname(folder));
            }
            // On macOS, what a folder made here would inherit from the folder above counts before it is made.
            const inherits = process.platform === "darwin" ? macAccessListProblem(dirname(folder), "set CARGO_TARGET_DIR to a folder of your own for the account's builds", "folders") : undefined;
            if (inherits !== undefined)
                return { problem: inherits };
            try {
                mkdirSync(folder, { mode: 0o700 });
                made.add(folder);
            }
            catch (error) {
                if (error.code !== "EEXIST")
                    return { problem: `ACCOUNT TARGET: ${printedPath(folder)} can't be made: ${error.message}` };
            }
            found = lstatSync(folder, { throwIfNoEntry: false });
        }
        // On Windows, a folder that wasn't there at the first look, made by this run or by another since, is made private
        // (one of the account's own) and read, what a folder made in it inherits included, before anything is made in it
        // or changed through it.
        const changed = windows && (!there.has(folder) || made.has(folder) || identity(folder) !== there.get(folder));
        unexpected ||= changed;
        const problem = folderProblem(folder, found, mine(folder)) ?? (changed ? windowsAclProblem([folder], mine, made, outside, new Set([folder])) : undefined);
        if (problem !== undefined)
            return { problem };
    }
    // Then, when a folder wasn't as the first look found it, the whole chain is read again, so a folder that appeared or
    // was put in its place since, made by this run or not, is read too, and the account goes on only with every folder on
    // the way read at once.
    if (unexpected) {
        const problem = windowsAclProblem(chain, mine, new Set(), outside);
        if (problem !== undefined)
            return { problem };
    }
    return { made };
}
/**
 * Where `path` really is: its nearest folder that exists, where it really is (see realPath), and the rest of `path` as
 * written below it, so the folders the account looks at and makes are the real ones, and a link the person has on the way
 * to their home, as macOS's /var is, isn't taken for one put there.
 */
function physical(path) {
    const rest = [];
    let at = resolve(path);
    while (lstatSync(at, { throwIfNoEntry: false }) === undefined && dirname(at) !== at) {
        rest.unshift(basename(at));
        at = dirname(at);
    }
    return join(realPath(at), ...rest);
}
/**
 * The tag Cargo writes in a target folder it makes, which `cargo clean` requires before it removes anything there
 * (https://bford.info/cachedir/): the account makes its folders itself, private, so it writes the tag in each.
 */
const cacheDirTag = "Signature: 8a477f597d28d172789f06886806bc55\n# This file is a cache directory tag created by cargo.\n# For information about cache directory tags see https://bford.info/cachedir/\n";
/**
 * Writes Cargo's cache directory tag, as a new file only, in each of the account's folders `folders` that has none;
 * why one can't be written, or one there isn't Cargo's, or nothing. A tag already there is read, never written over: it
 * must be a regular file that starts with the tag's signature, as Cargo checks before it cleans, or the account stops
 * and says to remove it, since cargo clean would refuse the folder and leave stale builds the account would read.
 */
function tagged(folders) {
    const signature = cacheDirTag.slice(0, cacheDirTag.indexOf("\n"));
    for (const folder of folders) {
        const tag = join(folder, "CACHEDIR.TAG");
        try {
            writeFileSync(tag, cacheDirTag, { flag: "wx", mode: 0o600 });
            continue;
        }
        catch (error) {
            if (error.code !== "EEXIST")
                return `ACCOUNT TARGET: Cargo's cache directory tag can't be written in ${printedPath(folder)}, so cargo clean wouldn't clean there: ${error.message}`;
        }
        // The tag there, read only from the regular file its name holds itself: opened without following a link or waiting
        // on a pipe or device, then that same file by its name, looked at without following one (Windows has no O_NOFOLLOW),
        // and no more of it than the signature.
        let start = "";
        try {
            const descriptor = openSync(tag, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
            try {
                const opened = fstatSync(descriptor, { bigint: true });
                const named = lstatSync(tag, { bigint: true, throwIfNoEntry: false });
                if (opened.isFile() && named?.isFile() === true && named.dev === opened.dev && named.ino === opened.ino) {
                    const bytes = Buffer.alloc(signature.length);
                    start = bytes.subarray(0, readSync(descriptor, bytes, 0, bytes.length, 0)).toString("latin1");
                }
            }
            finally {
                closeSync(descriptor);
            }
        }
        catch {
            start = "";
        }
        if (start !== signature)
            return `ACCOUNT TARGET: ${printedPath(tag)} isn't Cargo's cache directory tag (a regular file that starts with "${signature}"), so cargo clean wouldn't clean ${printedPath(folder)}: remove it, so the account writes it again`;
    }
    return undefined;
}
/**
 * The targets one trust account has placed, each by its crate and the settings that place it, for that account alone:
 * its first look checks the whole way to the folder (see privateChain), which no other user can change once it passed,
 * so the rest of the same account builds and cleans there without asking the system again, as on Windows each look
 * starts PowerShell. Each trustAccount starts with none; outside one, every call looks again.
 */
const placements = new AsyncLocalStorage();
/** Where each target the account placed was checked from: the account's own folder above it and the checkout. */
const placedFrom = new Map();
/**
 * The account's folder `folder`, one of a placed target's folders (see accountFolders), after the whole way to it is
 * checked again, as its first look did (see privateChain), with Cargo's tag in it: each cleanup and removal there looks
 * again first, since the account's own builds run the checkout's build scripts, which run as the user. Throws with the
 * reason when it no longer passes, or when it isn't a folder the account placed, and nothing is cleaned.
 */
function checkedAgain(folder) {
    const target = [...placedFrom.keys()].find(placed => accountFolders(placed).includes(folder));
    if (target === undefined)
        throw new Error(`ACCOUNT TARGET: ${printedPath(folder)} isn't a folder the account placed, so nothing is cleaned there`);
    const { own, checkout } = placedFrom.get(target);
    const placed = privateChain(accountFolders(target), own, checkout);
    if ("problem" in placed)
        throw new Error(placed.problem);
    const untagged = tagged(accountFolders(target));
    if (untagged !== undefined)
        throw new Error(untagged);
    return folder;
}
/** Where the account builds the crate at `crate` (see accountTargetPlace), looked up once a trust account. */
function placedTarget(crate, metadata) {
    const placed = placements.getStore();
    const key = JSON.stringify([resolve(crate), process.env.CARGO_TARGET_DIR ?? null, toolsHome()]);
    const known = placed?.get(key);
    if (known !== undefined)
        return { target: known };
    const found = accountTargetPlace(crate, metadata);
    if ("target" in found)
        placed?.set(key, found.target);
    return found;
}
function accountTargetPlace(crate, _metadata) {
    const project = projectRootOf(crate);
    const insideCheckout = (folder, what) => under(folder, [project, realPath(project)]) || under(realPath(folder), [realPath(project)])
        ? { problem: `ACCOUNT TARGET: ${what}, ${printedPath(folder)}, is inside the checkout ${printedPath(project)}, whose names the checkout controls: name a folder of your own outside it` }
        : undefined;
    // A relative CARGO_TARGET_DIR is taken from the crate, as cargo run there takes it, so the account's builds of the
    // crate and of its copies, which run in other folders, share one folder. It is held to the same rule: outside the
    // checkout, every folder on its way this user's or the system's and writable by no one else, and the account's own
    // folder in it private to this user.
    if (process.env.CARGO_TARGET_DIR) {
        const base = physical(resolve(crate, process.env.CARGO_TARGET_DIR));
        const inside = insideCheckout(base, "CARGO_TARGET_DIR");
        if (inside !== undefined)
            return inside;
        const checkout = createHash("sha256").update(project).digest("hex").slice(0, 16);
        const target = join(base, "pdd-kit-account", checkout);
        const placed = privateChain(accountFolders(target), dirname(target), project);
        if ("problem" in placed)
            return placed;
        const untagged = tagged(accountFolders(target));
        if (untagged !== undefined)
            return { problem: untagged };
        const outside = insideCheckout(base, "CARGO_TARGET_DIR");
        if (outside !== undefined)
            return outside;
        placedFrom.set(target, { own: dirname(target), checkout: project });
        return { target };
    }
    const state = physical(dirname(toolsHome()));
    const inside = insideCheckout(state, "pdd-kit's state folder (the folder above PDD_KIT_TOOLS_HOME)");
    if (inside !== undefined)
        return inside;
    const home = join(state, "verus", "targets");
    const target = join(home, createHash("sha256").update(realPath(project)).digest("hex"));
    const placed = privateChain(accountFolders(target), home, project);
    if ("problem" in placed)
        return placed;
    const untagged = tagged(accountFolders(target));
    if (untagged !== undefined)
        return { problem: untagged };
    placedFrom.set(target, { own: home, checkout: project });
    const marked = placed.made.has(home);
    // Only a folder of the account's targets that this run made is marked as pdd-kit's, so uninstall removes only that;
    // one that was there before stays unmarked, and uninstall keeps it.
    if (marked) {
        try {
            writeFileSync(join(home, accountTargetsMark.name), accountTargetsMark.text, { flag: "wx", mode: 0o600 });
        }
        catch (error) {
            return { problem: `ACCOUNT TARGET: ${printedPath(home)} can't be marked as pdd-kit's: ${error.message}` };
        }
    }
    return { target };
}
/** The name a Cargo target's crate has in paths, `web_frontend` for the target `web-frontend`. */
const crateNameOf = (target) => target.replace(/-/g, "_");
/**
 * Runs Verus with `--log vir` on one target of the crate at `crate`, whose crate is named `crateName`, and reads its log,
 * counting only that crate's own items, with where rustc places each trait impl (`--log impl-names`). `project` is the
 * project the crate belongs to (see projectRootOf).
 */
async function targetAccount(crate, packageName, crateName, flags, run, verusVersion, target, verusArgs = [], project = projectRootOf(crate), metadata) {
    // Verus empties its log directory at the start of every invocation, so each crate target gets a run and a directory of its own.
    // Every `cargo clean -p` here runs with no time limit: it waits for cargo's lock on a target directory another build
    // holds, and one cut short leaves the crate fresh, so Verus wouldn't run and the account would fail for nothing.
    const logs = await mkdtemp(join(tmpdir(), "pdd-kit-verus-vir-"));
    try {
        await run(["cargo", "clean", "-p", packageName, "--target-dir", checkedAgain(target)], { cwd: crate });
        // Only the crates of the target's package, the root, get `--output-json`: each writes its JSON document on standard
        // output, whatever a crate of another package prints of its own.
        const command = ["cargo", "verus", "verify", "--target-dir", target, "--fwd-verus-args-to", "roots", "-p", packageName, ...flags, "--", ...verusArgs, "--output-json", "--log", "vir", "--log", "impl-names", "--log-dir", logs];
        // In the C locale, as the reader reads what the tools print.
        const result = await run(command, { cwd: crate, env: { LC_ALL: "C" } });
        const output = `${result.stdout}${result.stderr}`;
        const lines = [`$ ${command.map(printedPath).join(" ")}   (in ${printedPath(crate)})`, `exit ${result.exit_code ?? "none"}${result.timed_out ? ", timed out" : ""}`];
        // Its standard output is read into the ledger only for the account the caller keeps (see settled).
        // The atoms Verus's VIR printer stopped on (see renamedAccount): only from a run that exited 101, as cargo does when a
        // panic stops the compiler, with its standard error kept whole.
        const printerStops = result.exit_code === 101 && result.stderr_truncated !== true ? readPrinterStops(result.stderr) : [];
        const outcome = { exit: result.exit_code, output, stdout: result.stdout, truncated: result.stdout_truncated === true, subject: `${packageName} ${flags.join(" ")}`, printerStops };
        const text = await readFile(join(logs, "crate.vir"), "utf8").catch(() => undefined);
        if (text === undefined)
            return { ...outcome, lines: [...lines, "Verus wrote no VIR log, so nothing was read. Last output:", printedTail(lastChars(output, 1_500))], unreadable: "no log" };
        try {
            const log = readVirLog(text);
            const own = log.functions.filter(entry => !isVstdPath(entry.owningModule) && crateOf(entry.owningModule) === crateName);
            lines.push(`--- ${own.length} function(s) Verus checked or trusts in ${crateName} (a function marked #[verifier::external], or outside verus!, is not in the log; a verified crate it depends on is audited on its own)`);
            for (const fn of own)
                lines.push(`${printedPath(fn.span.file)}:${fn.span.line} ${fn.mode} ${friendlyName(fn.path)}`);
            const names = await readFile(join(logs, "crate.impl_names"), "utf8").then(names => readImplNames(names, log)).catch((error) => error instanceof VirLogError ? error : undefined);
            if (!(names instanceof Map))
                lines.push(`Verus's impl names (--log impl-names) can't be read${names === undefined ? "" : `: ${names.message}`}, so no trait impl Verus ignores has a place for its TRUSTED comment`);
            const items = trustItems(log, { crate: crateName, ...names instanceof Map ? { implNames: names } : {} });
            lines.push(`--- ${items.length} trusted or assumed item(s)`, ...items.length ? describeTrustItems(items) : ["none"]);
            // The crate's own functions and datatypes, each with the file it is in, which tells a binary's from its library's of one name.
            const verified = new Set([...own.map(fn => `${fn.path} ${fn.span.file}`), ...log.datatypes.filter(entry => !isVstdPath(entry.owningModule) && crateOf(entry.owningModule) === crateName).map(entry => `${entry.path} ${entry.span.file}`)]);
            const resolutions = await checkResolutions(text, log, own, crate, project, crateName, packageName, flags, run, target, verusArgs, metadata);
            lines.push(...resolutions.lines);
            // The crate's own functions whose bodies Verus checked: no spec function, no assume_specification, no external_body,
            // and none holding an assumption, each where its declaration starts. One whose start the log doesn't place to the
            // column can't be told from another on its line, so it is none.
            const checked = own.filter(fn => fn.mode !== "Spec" && fn.proxy === undefined && fn.attributes.get("is_external_body") !== "true" && !fn.assumptions.length)
                .flatMap(fn => fn.span.column === undefined ? [] : [{ file: fn.span.file, line: fn.span.line, column: fn.span.column, name: lastRustSegment(friendlyName(fn.path)) }]);
            return { ...outcome, lines, items, ...names instanceof Map ? { implNames: names } : {}, ghost: ghostPaths(log), ghostTraits: ghostTraitPaths(log), verified, checked, vir: virFacts(log, crateName), problems: resolutions.problems };
        }
        catch (error) {
            const why = error instanceof VirLogError ? error.message : String(error);
            return { ...outcome, lines: [...lines, `The VIR log can't be read: ${why}. Its format is the pinned Verus release's (${verusVersion}); read crate.vir by hand with \`--log vir\`.`, printedTail(lastChars(result.stderr, 600))], unreadable: why };
        }
    }
    finally {
        await rm(logs, { recursive: true, force: true });
    }
}
/**
 * Verus's refusal of an opaque spec of a library type, an `external_type_specification` with `external_body`, in code
 * `--no-cheating` doesn't trust (rust_verify/src/rust_to_vir_adts.rs), which it makes before it checks any function.
 */
const opaqueSpecRefusal = "`external_type_specification` cannot be used with `external_body` in untrusted code";
/**
 * Whether an `assume(has_resolved(…))` the log reads as Verus's own resolution inference (`VirFunction.resolutions` of
 * `functions`, the target's own; `log` is the whole log, read from `text`) may be one the crate wrote, as lines to print
 * and problems that fail the account: a macro can write one with the same spans, and the log can't tell them apart.
 * Verus checks `--no-cheating` on each function before its resolution inference adds assumes of its own, so a run with
 * it reports every `assume` written in the crate, whatever wrote it, except in a function `#[verus::trusted]` lets
 * assume. So when there are any, the target runs again with `--no-cheating --no-verify`. It must get as far as writing
 * its log, which Verus writes only once every function passed that check, and report no more `assume`s than the log
 * shows as the crate's; and no `#[verus::trusted]` function may hold one that reads as Verus's. A run that stops only on
 * {@link opaqueSpecRefusal} is run again on a copy with each such spec, and the crate's own type one is of,
 * `#[verus::trusted]` (see markedSpecs), and that run counts only if its log is the crate's, the same in every form
 * spans and strings aside (see logDrift): it checked the crate that was verified, and the marks changed nothing else.
 */
async function checkResolutions(text, log, functions, crate, project, crateName, packageName, flags, run, target, verusArgs, metadata) {
    const inferred = functions.filter(fn => fn.resolutions.length);
    if (!inferred.length)
        return { lines: [], problems: [] };
    const label = `${packageName} ${flags.join(" ")}`;
    const count = inferred.reduce((sum, fn) => sum + fn.resolutions.length, 0);
    const problems = inferred.filter(fn => fn.attributes.get("no_cheating_trusted") === "true").map(fn => `TRUSTED RESOLUTION ${label}: ${friendlyName(fn.path)} (${printedPath(fn.span.file)}:${fn.span.line}) is #[verus::trusted], which lets --no-cheating accept its assumes, and holds an assume(has_resolved(…)) at ${fn.resolutions.map(at => `${printedPath(at.file)}:${at.line}`).join(", ")} that reads as Verus's own resolution inference, which a macro can write alike: take #[verus::trusted] off it`);
    const shown = functions.filter(fn => fn.attributes.get("no_cheating_trusted") !== "true").reduce((sum, fn) => sum + fn.assumptions.length, 0);
    const lines = [];
    const noCheating = async (where, shownAs) => {
        const logs = await mkdtemp(join(tmpdir(), "pdd-kit-verus-no-cheating-"));
        try {
            await run(["cargo", "clean", "-p", packageName, "--target-dir", checkedAgain(target)], { cwd: where });
            const command = ["cargo", "verus", "verify", "--target-dir", target, "--fwd-verus-args-to", "roots", "-p", packageName, ...flags, "--", ...verusArgs, "--no-verify", "--no-cheating", "--log", "vir", "--log-dir", logs];
            const result = await run(command, { cwd: where });
            const output = `${result.stdout}${result.stderr}`;
            const written = await readFile(join(logs, "crate.vir"), "utf8").catch(() => undefined);
            const reported = output.split("`assume`/`admit` not allowed with `--no-cheating`").length - 1;
            const cut = cutShort(result);
            lines.push(`$ ${command.map(printedPath).join(" ")}   (${shownAs}): ${cut !== undefined ? cut : written === undefined ? `stopped before checking every function (exit ${result.exit_code ?? "none"})` : `${reported} assume or admit written in the crate, beside the ${count} assume(has_resolved(…)) the log reads as Verus's own resolution inference`}`);
            return { output, reported, log: written, cut };
        }
        finally {
            await rm(logs, { recursive: true, force: true });
        }
    };
    let pass = await noCheating(crate, `in ${printedPath(crate)}`);
    let unchecked;
    // A run counts only when it ran to its end: Verus writes its log before the diagnostics it defers, so a run stopped
    // after the log can have left refusals unprinted. And its log counts only when it reads whole and is the crate's.
    if (pass.cut !== undefined)
        unchecked = pass.cut;
    else if (pass.log !== undefined) {
        const drift = logDrift(text, pass.log);
        if (drift.length)
            unchecked = `its log isn't the crate's, so it may have been cut short or checked other code than Verus verified: ${drift.join("; ")}`;
    }
    else {
        const errors = [...pass.output.matchAll(/^error(?:\[[A-Z0-9]+\])?: (.*)$/gm)].map(match => match[1]).filter(error => !/^could not compile /.test(error));
        const others = errors.filter(error => error !== opaqueSpecRefusal);
        if (!errors.length || others.length)
            unchecked = `it stopped before checking every function, on ${others.length ? others.map(error => JSON.stringify(error)).join(", ") : "no error it named"}`;
        else {
            const copy = await markedSpecs(crate, project, run, log, crateName, metadata);
            if ("problem" in copy)
                unchecked = `it stopped on ${JSON.stringify(opaqueSpecRefusal)}, and ${copy.problem}`;
            else {
                try {
                    pass = await noCheating(copy.crate, "in a copy with each opaque external_type_specification #[verus::trusted]");
                }
                finally {
                    await copy.copy.remove();
                }
                if (pass.cut !== undefined)
                    unchecked = pass.cut;
                else if (pass.log === undefined)
                    unchecked = "it stopped before checking every function even with each opaque external_type_specification #[verus::trusted]";
                else {
                    const drift = logDrift(text, pass.log);
                    if (drift.length)
                        unchecked = `with each opaque external_type_specification #[verus::trusted], its log isn't the crate's, so it checked other code than Verus verified: ${drift.join("; ")}`;
                }
            }
        }
    }
    if (unchecked !== undefined)
        problems.push(`UNCHECKED RESOLUTION ${label}: the log shows ${count} assume(has_resolved(…)) that read as Verus's own resolution inference, and Verus with --no-cheating, which finds any written in the crate, didn't check them: ${unchecked}; so whether the crate wrote one is unknown: ${printedTail(lastChars(pass.output.trim(), 600))}`);
    else if (pass.reported > shown)
        problems.push(`WRITTEN RESOLUTION ${label}: Verus with --no-cheating, checked before its resolution inference adds assumes of its own, reports ${pass.reported} assume or admit written in the crate, and its log shows ${shown} as the crate's, so the crate wrote ${pass.reported - shown} of the assume(has_resolved(…)) the log reads as Verus's own (in ${inferred.map(fn => friendlyName(fn.path)).join(", ")}), as a macro can: each is an unproven assumption`);
    return { lines, problems };
}
/**
 * Why a cargo run didn't run to its end, or undefined when it did: it exited 0, or it exited with the compiler's closing
 * count of exactly the errors it printed (`could not compile … due to N previous errors`), so every diagnostic, the ones
 * Verus defers past its log among them, was printed, and the runner kept all of it. A run that couldn't start, was
 * stopped by a signal or a deadline, had its output cut by the runner, or exited otherwise, is cut short.
 */
function cutShort(result) {
    // The output's lines, split where `^` and `$` split it with the m flag; account-run-rules.ts reads each line, and decides.
    const lines = `${result.stdout}${result.stderr}`.split(/[\n\r\u2028\u2029]/);
    const closings = lines.map(closingCount).filter(count => count >= 0);
    const errorLines = lines.filter(isErrorLine).length;
    // The runner keeps only so much output: a count of refusals read from part of it says nothing.
    const truncated = result.stdout_truncated === true || result.stderr_truncated === true;
    const exitCode = result.exit_code ?? -1;
    // An exit status is a whole number; one that isn't, which no process gives, is read as no exit 0.
    if (!Number.isSafeInteger(exitCode))
        return cutShort({ ...result, exit_code: -1 });
    switch (runCut(result.error === undefined, result.timed_out, result.exit_code === null, truncated, exitCode, closings, errorLines)) {
        case 0: return undefined;
        case 1: return `it couldn't be run: ${result.error}`;
        case 2: return "it was stopped at its deadline before it ran to its end";
        case 3: return "it was stopped by a signal before it ran to its end";
        case 4: return "the runner cut its output short, so the errors it printed can't all be counted";
        default: return `it exited ${result.exit_code} without the compiler's count of the errors it printed, so it may not have run to its end`;
    }
}
/**
 * A digest of a top-level form of a VIR log that two logs of the same code share: every string (a span, a file's name)
 * left out, and each closure type's number, rustc's DefIndex of the closure (`TypX::AnonymousClosure`'s last field),
 * which an attribute elsewhere in the crate shifts, replaced by its order of first appearance in the log so far
 * (`closures`, one map for the whole log), so one closure named in two forms stays one, and two stay two.
 */
function formDigest(form, closures) {
    const blank = (node) => {
        if (node.t === "str")
            return { t: "str", s: "" };
        if (node.t !== "list")
            return node;
        const last = node.i.at(-1);
        const closure = node.i[0]?.t === "atom" && node.i[0].s === "Typ" && node.i[1]?.t === "atom" && node.i[1].s === "AnonymousClosure" && last?.t === "atom";
        return { t: "list", i: node.i.map((item, at) => {
                if (!closure || at !== node.i.length - 1 || item.t !== "atom")
                    return blank(item);
                if (!closures.has(item.s))
                    closures.set(item.s, `closure${closures.size}`);
                return { t: "atom", s: closures.get(item.s) };
            }) };
    };
    return createHash("sha256").update(printNode(blank(form))).digest("hex");
}
/** A function's Rust name, or a form's head, to name a form that differs. */
function formName(form) {
    const fn = form.t === "list" && form.i[2]?.t === "list" ? fieldsOf(form.i[2]).get("name") : undefined;
    const path = fn?.t === "list" && fn.i[1]?.t === "atom" && fn.i[1].s === ":path" ? pathText(fn.i[2]) : undefined;
    return path !== undefined ? `function ${friendlyName(path)}` : form.t === "list" ? printNode(form.i[form.i[0]?.t === "atom" && form.i[0].s === "@" && form.i[2]?.t === "list" ? 2 : 0]).split(" ")[0].replace(/^\(/, "") : printNode(form);
}
/**
 * How the VIR log `retry` of the run with `--no-cheating` on a copy with marked specs differs from `original`, the log of
 * the crate as Verus verified it: each form of either, in order, must be the other's, by its {@link formDigest}. A form
 * that differs, a function, a datatype, a trait or an impl, means the marks changed what Verus compiled (a macro or a
 * build script that saw them, a function they made trusted), so that run's count says nothing of the crate. Each
 * difference is named by the function's Rust name, or the form's head. Each log is read one form at a time and only
 * its digests are kept, so two logs of a large crate fit in the heap.
 */
function logDrift(original, retry) {
    const forms = (text) => {
        const read = [];
        const closures = new Map();
        eachVirForm(text, form => read.push({ digest: formDigest(form, closures), name: formName(form) }));
        return read;
    };
    let before;
    let after;
    try {
        [before, after] = [forms(original), forms(retry)];
    }
    catch (error) {
        if (!(error instanceof VirLogError))
            throw error;
        return [`a log can't be read: ${error.message}`];
    }
    // account-run-rules.ts compares the digests: -1 when the numbers of forms differ, then each place whose digest differs.
    return driftOf(before.map(form => form.digest), after.map(form => form.digest))
        .map(at => at === -1 ? `it holds ${after.length} forms, and the crate's ${before.length}` : `${before[at].name} differs`);
}
/**
 * Whether the struct, enum or union whose item starts at `at` in masked Rust `code` holds nothing an item could be nested
 * in, so trust given to it reaches nothing else (`no_cheating::effective_trust` walks an item's parents). An item can be
 * nested only in a block, so its definition holds no brace but its body's and an enum variant's fields' (a variant's
 * name and its brace directly in the enum's body, never in a parenthesis or a bracket), no `=` (a discriminant, a
 * generic default), macro call or `where`, and its generics no bound.
 */
function plainType(code, at) {
    const head = /^(?:pub(?:\s*\([^)]*\))?\s+)?(struct|enum|union)\s+[A-Za-z_][A-Za-z0-9_]*/.exec(code.slice(at, at + 400));
    if (head === null)
        return false;
    let end = at + head[0].length;
    while (end < code.length && !"{(;".includes(code[end]))
        end++;
    const generics = code.slice(at + head[0].length, end);
    if (code[end] === "(")
        end = closingBracket(code, end);
    while (end < code.length && !"{;".includes(code[end]))
        end++;
    const body = code[end] === "{" ? end : -1;
    end = body >= 0 ? closingBracket(code, end) : end + 1;
    if (/[=!:{}]/.test(generics) || /[=!]|\bwhere\b/.test(code.slice(at, end)))
        return false;
    const open = [];
    for (let index = at; index < end; index++) {
        const char = code[index];
        if (char === "{") {
            const variant = head[1] === "enum" && open.length === 1 && open[0] === "{" && /[A-Za-z0-9_]\s*$/.test(code.slice(body, index));
            if (index !== body && !variant)
                return false;
            open.push(char);
        }
        else if (char === "(" || char === "[")
            open.push(char);
        else if (char === "}" || char === ")" || char === "]")
            open.pop();
    }
    return true;
}
/** rustc's own derives, by their last segment, which write what they write whatever else the item carries. */
const builtinDerives = new Set(["Clone", "Copy", "Debug", "Default", "Eq", "Hash", "Ord", "PartialEq", "PartialOrd"]);
function itemAttributes(code, at) {
    const found = [];
    let cursor = at;
    for (const attribute of attributes(code).filter(entry => entry.end <= at).reverse()) {
        if (code.slice(attribute.end, cursor).trim() !== "")
            break;
        cursor = attribute.start;
        found.push(attribute);
    }
    return found;
}
/**
 * Whether the outer attributes of the item at `at` in masked Rust `code` are all ones no macro reads: Verus's own
 * (`verifier::…`), doc comments, lints, `cfg`, `repr`, `non_exhaustive`, `must_use`, and `derive` of rustc's own derives
 * only. A derive or an attribute macro sees every attribute of its item, a mark among them, and can write other code
 * when it does.
 */
function inertAttributes(code, at) {
    for (const attribute of itemAttributes(code, at)) {
        const inner = attribute.inner.trim();
        const derive = /^derive\s*\(([^]*)\)$/.exec(inner);
        if (derive) {
            if (!derive[1].split(",").map(entry => entry.replace(/\s+/g, "").replace(/^::/, "")).filter(Boolean).every(path => {
                const segments = path.split("::");
                return (segments.length === 1 || segments[0] === "core" || segments[0] === "std") && builtinDerives.has(segments.at(-1));
            }))
                return false;
        }
        else if (!/^(?:verifier\s*(?:::|\()|doc\b|allow\b|warn\b|deny\b|forbid\b|expect\b|cfg\s*\(|repr\s*\(|non_exhaustive$|must_use\b)/.test(inner))
            return false;
    }
    return true;
}
/**
 * A copy of the crate at `crate`'s build (see copyBuild), in which each opaque spec of a library type, an item marked
 * `external_type_specification` in a package of the build, is `#[verus::trusted]`, so the run with `--no-cheating` gets
 * past {@link opaqueSpecRefusal}; with the crate's own folder in the copy. Trust reaches every item nested in the one it
 * marks, so a spec is marked only when it is one plain `struct S(Type);` with no block, array, macro call or `where` in
 * it, outside any `macro_rules!` body. Trusted code may name only trusted items of the crate, so where a spec is of a
 * type of the crate `crateName` (its path in `log`, Verus's own reading of the spec), that one type is marked too, found
 * by its module and name in the crate's own sources (`src/a/b.rs` or `src/a/b/mod.rs` is the module `a::b`) and held to
 * {@link plainType}; a type it names in turn isn't. A macro that read a mark could write other code, so a marked item
 * carries no attribute but inert ones (see inertAttributes). A spec or a type that can't be marked so is the problem.
 */
async function markedSpecs(crate, project, run, log, crateName, metadata) {
    let graph = metadata;
    if (graph === undefined) {
        const found = await cargoMetadata(crate, run, true);
        if (found.error !== undefined)
            return { problem: `which folders the build needs is unknown: ${found.error}` };
        graph = found.metadata;
    }
    const build = buildFolders(crate, graph, project);
    const marks = new Map();
    const mark = (source, at) => {
        if (!marks.has(source.path))
            marks.set(source.path, { source, at: new Set() });
        marks.get(source.path).at.add(at);
    };
    const where = (path, code, at) => `${printedPath(relative(build.base, realPath(path)).split(sep).join("/"))}:${lineOf(code, at)}`;
    for (const folder of build.packages) {
        for (const path of await rustSources(folder)) {
            const source = await readSource(path);
            const bodies = macroDefinitions(source.code);
            for (const spec of attributes(source.code).filter(attribute => /\bexternal_type_specification\b/.test(attribute.inner))) {
                const at = pastAttributes(source.code, spec.end);
                const opaque = itemAttributes(source.code, at).some(attribute => /^\s*(?:verifier|verus)\s*(?:::|\()/.test(attribute.inner) && /\bexternal_body\b/.test(attribute.inner));
                if (!opaque)
                    continue;
                const item = /^(?:pub(?:\s*\([^)]*\))?\s+)?struct\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:<[^;{}[\]!]*>)?\s*\([^;{}[\]!]*\)\s*;/.exec(source.code.slice(at, at + 2000));
                if (item === null || /\bwhere\b/.test(item[0]) || bodies.some(body => body.start <= spec.start && spec.start < body.end))
                    return { problem: `the external_type_specification at ${where(path, source.code, spec.start)} isn't one plain struct S(Type); with no block, array, macro call or where in it, outside any macro_rules! body, so trust given to it could reach an item nested in it` };
                if (!inertAttributes(source.code, at))
                    return { problem: `the external_type_specification at ${where(path, source.code, spec.start)} carries a derive or an attribute macro, which would see the #[verus::trusted] it is marked with and could write other code for it` };
                mark(source, at);
            }
        }
    }
    const own = log.datatypes.filter(entry => entry.proxy && !entry.transparent && entry.path.split("::")[0] === crateName).map(entry => friendlyName(entry.path).split("::").slice(1));
    if (own.length) {
        const sources = await Promise.all((await rustSources(join(crate, "src"))).map(readSource));
        for (const named of own) {
            const found = [];
            for (const source of sources) {
                const file = relative(join(crate, "src"), source.path).replace(/\.rs$/, "").split(sep);
                const fileModules = file.length === 1 && ["lib", "main"].includes(file[0]) ? [] : file.at(-1) === "mod" ? file.slice(0, -1) : file;
                const bodies = macroDefinitions(source.code);
                const heads = itemHeads(source.code).filter(at => !bodies.some(body => body.start <= at && at < body.end) && new RegExp(`^(?:pub(?:\\s*\\([^)]*\\))?\\s+)?(?:struct|enum|union)\\s+${named.at(-1)}\\b`).test(source.code.slice(at, at + 400)));
                const places = placesOf(source.code, heads);
                for (const at of heads)
                    if (places.get(at).direct && [...fileModules, ...places.get(at).modules].join("::") === named.slice(0, -1).join("::"))
                        found.push({ source, at });
            }
            if (found.length !== 1)
                return { problem: `the crate's type ${crateName}::${named.join("::")}, which an external_type_specification is of, is defined ${found.length ? `${found.length} times` : "nowhere"} its sources show directly in a module, so it can't be marked #[verus::trusted] for the spec to name it` };
            const [{ source, at }] = found;
            if (!plainType(source.code, at))
                return { problem: `the crate's type ${crateName}::${named.join("::")} at ${where(source.path, source.code, at)}, which an external_type_specification is of, holds a block, a =, a macro call, a where or a generic bound, where an item could be nested, so trust given to it could reach that item` };
            if (!inertAttributes(source.code, at))
                return { problem: `the crate's type ${crateName}::${named.join("::")} at ${where(source.path, source.code, at)}, which an external_type_specification is of, carries a derive or an attribute macro other than rustc's own derives, which would see the #[verus::trusted] it is marked with and could write other code for it` };
            mark(source, at);
        }
    }
    const copy = await copyBuild(build);
    for (const { source, at } of marks.values()) {
        let text = source.text;
        for (const position of [...at].sort((a, b) => b - a))
            text = `${text.slice(0, position)}#[verus::trusted] ${text.slice(position)}`;
        await writeFile(copy.at(source.path), text);
    }
    return { copy, crate: copy.at(crate) };
}
/**
 * `path` with every link in it followed and each name as the file system stores it (see realPathAsStored), or `path`
 * itself when it can't be: so the folders the trust boundary compares are the same whichever spelling names them.
 */
function realPath(path) {
    try {
        return realPathAsStored(path);
    }
    catch {
        return resolve(path);
    }
}
function buildFolders(crate, metadata, project = projectRootOf(crate)) {
    const packages = [...new Set([realPath(crate), ...metadata.packages.flatMap(entry => entry.source == null && entry.manifest_path !== undefined ? [realPath(dirname(entry.manifest_path))] : [])])];
    const all = [...new Set([realPath(project), ...metadata.workspace_root === undefined ? [] : [realPath(metadata.workspace_root)], ...packages])].sort((a, b) => a.length - b.length);
    const folders = all.filter((folder, index) => !all.slice(0, index).some(outer => folder === outer || folder.startsWith(`${outer}${sep}`)));
    const split = folders.map(folder => folder.split(sep));
    const common = split[0].slice(0, split.reduce((length, folder) => {
        let at = 0;
        while (at < length && folder[at] === split[0][at])
            at++;
        return at;
    }, split[0].length));
    return { base: common.join(sep) || sep, folders, packages };
}
/** A copy of `build`'s folders in a new temporary folder, each at its place under `base`, build output and version control left out. */
async function copyBuild(build) {
    const root = realPath(await mkdtemp(join(tmpdir(), "pdd-kit-verus-copy-")));
    const at = (path) => {
        const place = relative(build.base, realPath(path));
        if (place === ".." || place.startsWith(`..${sep}`) || isAbsolute(place))
            throw new Error(`${printedPath(path)} isn't under ${printedPath(build.base)}, the folder a copy of the build is of`);
        return join(root, place);
    };
    const copy = { at, original: text => text.split(root).join(build.base), remove: () => rm(root, { recursive: true, force: true }) };
    try {
        for (const folder of build.folders)
            await cp(folder, at(folder), { recursive: true, filter: source => !/(^|[\\/])(target|\.git|node_modules|\.lake)$/.test(source) });
    }
    catch (error) {
        await copy.remove();
        throw error;
    }
    return copy;
}
/** Every .rs file under `dir`, skipping build output and version control. */
async function rustSources(dir) {
    const found = [];
    for (const entry of await readdir(dir, { withFileTypes: true }).catch(() => [])) {
        if ([".git", "target", "node_modules", ".lake"].includes(entry.name))
            continue;
        const path = join(dir, entry.name);
        if (entry.isDirectory())
            found.push(...await rustSources(path));
        else if (entry.name.endsWith(".rs"))
            found.push(path);
    }
    return found;
}
/**
 * The account the caller keeps, with its run's standard output read into the ledger: Verus's JSON documents of the
 * package's crates, read whole, each line that can't be read unread; output the runner cut short incomplete, and none of
 * it read as a document. The errors Verus counted are in the plain lines of the crates of other packages and in the
 * documents of the package's.
 */
function settled(ledger, { stdout, truncated, subject, printerStops: _, ...account }) {
    const lines = [...account.lines];
    const documents = ledger.records(readVerusDocuments(stdout), `${subject}'s output`, lines);
    if (truncated) {
        lines.push(ledger.incomplete(`INCOMPLETE ${subject}: the runner cut its standard output short, so Verus's results for it can't be read whole`));
        documents.length = 0;
    }
    const counted = [verificationErrors(account.output), ...documents.map(document => document.errors)].filter((count) => count !== undefined);
    return { ...account, lines, documents, ...counted.length ? { errors: counted.reduce((sum, count) => sum + count, 0) } : {} };
}
/**
 * The same target's account from a copy of the project in which every non-ASCII identifier has an ASCII stand-in, since
 * Verus's VIR logger panics on such an identifier; every printed line names the source's own identifiers again. The copy
 * is of the crate's build (see buildFolders), so `#[path]` modules and path dependencies come along. Only a first run
 * the printer stopped on an atom that holds one of those identifiers (its `printerStops`, see readPrinterStops) is set
 * aside for it: any other failure stays the account's, and this gives back undefined.
 */
async function renamedAccount(crate, packageName, crateName, flags, run, verusVersion, metadata, printerStops) {
    const build = buildFolders(crate, metadata);
    const sources = (await Promise.all(build.folders.map(rustSources))).flat();
    const texts = await Promise.all(sources.map(path => readFile(path, "utf8")));
    const standIns = asciiStandIns(texts);
    // The identifier the printer stopped on, whole, compared as rustc spells it, in NFC, whatever spelling the source uses
    // (the copy renames the source's own): never one that is only part of a longer name in the atom.
    const names = (atom, name) => new RegExp(`(?<!\\p{ID_Continue})${name.normalize("NFC").replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?!\\p{ID_Continue})`, "u").test(atom.normalize("NFC"));
    if (!printerStops.some(atom => [...standIns.keys()].some(name => names(atom, name))))
        return undefined;
    const copy = await copyBuild(build);
    try {
        for (const [index, path] of sources.entries())
            await writeFile(copy.at(path), toStandIns(texts[index], standIns));
        // One target directory for every renamed copy of this crate, so what the tool prints names no temporary folder.
        const account = await targetAccount(copy.at(crate), packageName, crateName, flags, run, verusVersion, `${accountTarget(crate, metadata)}-ascii`, [], copy.at(projectRootOf(crate)));
        const back = (text) => fromStandIns(copy.original(text), standIns);
        return {
            exit: account.exit, output: account.output, stdout: back(account.stdout), truncated: account.truncated, subject: account.subject, printerStops: account.printerStops.map(back),
            lines: [`Verus's VIR log could not be read for ${packageName}, and its sources have ${standIns.size} non-ASCII identifier(s) (${[...standIns.keys()].join(", ")}), which this Verus's --log vir didn't get past. Read instead from a copy in which each has an ASCII stand-in; every name below is mapped back:`, ...account.lines.map(back)],
            ...account.items === undefined ? {} : { items: account.items.map(item => ({ ...item, path: back(item.path), file: back(item.file), detail: back(item.detail) })) },
            ...account.ghost === undefined ? {} : { ghost: new Set([...account.ghost].map(back)) },
            ...account.ghostTraits === undefined ? {} : { ghostTraits: new Set([...account.ghostTraits].map(back)) },
            ...account.verified === undefined ? {} : { verified: new Set([...account.verified].map(back)) },
            ...account.checked === undefined ? {} : { checked: account.checked.map(fn => ({ ...fn, file: back(fn.file), name: back(fn.name) })) },
            ...account.vir === undefined ? {} : { vir: { traits: new Set([...account.vir.traits].map(back)), types: new Set([...account.vir.types].map(back)), methods: account.vir.methods.map(method => ({ ...method, file: back(method.file), impl: back(method.impl), trait: back(method.trait), ...method.self === undefined ? {} : { self: back(method.self) } })) } },
            ...account.problems === undefined ? {} : { problems: account.problems.map(back) },
            ...account.unreadable === undefined ? {} : { unreadable: account.unreadable },
        };
    }
    finally {
        await copy.remove();
    }
}
/** The crate's one spec module: `#[cfg(verus_only)] mod verus_specs;` at its root, src/verus_specs.rs or src/verus_specs/mod.rs. */
const specModuleName = "verus_specs";
/**
 * The spec module's files, from the crate's folder: src/verus_specs.rs, and every file under src/verus_specs/ (its
 * mod.rs and the submodules it declares). A path that ends in `/` is the folder; a plan's gate and the account read it
 * alike.
 */
const specModulePaths = [`src/${specModuleName}.rs`, `src/${specModuleName}/`];
/** `files` from the crate's folder as absolute paths, a folder kept as one that ends in the separator. */
const absoluteFiles = (crate, files) => new Set(files.map(file => /[\\/]$/.test(file) ? `${resolve(crate, file)}${sep}` : resolve(crate, file)));
/** The ids of the specs of code outside `verus!`, which belong in the crate's spec module. */
const outsideSpecs = new Set(["assume_specification", "external_type_specification", "external_trait_specification"]);
/** Whether a package is one Verus verifies: `verify = true` under `[package.metadata.verus]`, or nothing known of it. */
const verifies = (entry) => entry.metadata === undefined || entry.metadata?.verus?.verify === true;
/** The project the crate at `dir` belongs to: the nearest folder at or above it with a `.git`, or `dir` itself. */
function projectRootOf(dir) {
    for (let at = resolve(dir);; at = dirname(at)) {
        if (existsSync(join(at, ".git")))
            return at;
        if (dirname(at) === at)
            return resolve(dir);
    }
}
/** The last line a verification run prints with its counts, read as the number of errors, or undefined when it printed none. */
const verificationErrors = (output) => {
    const counts = [...output.matchAll(/verification results:: (\d+) verified, (\d+) errors?/g)];
    return counts.length ? counts.reduce((sum, match) => sum + Number(match[2]), 0) : undefined;
};
/** Whether a command printed an expansion at all: an empty one, as when cargo finds the crate fresh, is nothing to check, never a clean result. */
const expansionPrinted = (output) => /^#!\[feature\(prelude_import\)\]/m.test(output);
/**
 * The flags that make rustc print its expansion followed by its record of each macro expansion: the macro that ran, by
 * its definition, where the code invoked it, and the syntax context of each name it wrote (see derives.ts).
 */
const expansionRecord = ["-Zunpretty=expanded,hygiene", "-Zverbose-internals"];
/**
 * The expansion of one target of the crate at `where` as a plain build compiles it, after `cargo clean -p`, in a target
 * directory of its own beside the account's (named for `crate`, the crate `where` is a copy of, if it is one), with the
 * Rust Verus runs on, whatever the crate's own build uses (see toolchainNote). `print` are the flags that say what
 * rustc prints: the expansion, or with {@link expansionRecord} the expansion and rustc's record of it.
 */
async function plainExpansion(where, packageName, flags, run, metadata, crate = where, print = ["-Zunpretty=expanded"]) {
    const target = `${accountTarget(crate, metadata)}-plain`;
    const verus = await verusToolchain(run, where);
    const env = { RUSTC_BOOTSTRAP: "1", ..."toolchain" in verus ? { RUSTUP_TOOLCHAIN: verus.toolchain } : {} };
    await run(["cargo", "clean", "-p", packageName, "--target-dir", checkedAgain(target)], { cwd: where, env });
    return run(["cargo", "rustc", "-q", "-p", packageName, ...flags, "--target-dir", target, "--", ...print], { cwd: where, env });
}
/** The Rust toolchain the Verus on PATH runs on, as `verus --version` names it (`1.100.0-x86_64-unknown-linux-gnu`), or why it names none. */
async function verusToolchain(run, cwd) {
    const version = await run(["verus", "--version"], { cwd, timeoutMs: quickTimeoutMs });
    const toolchain = /^\s*Toolchain:\s*(\S+)/m.exec(`${version.stdout}${version.stderr}`)?.[1];
    return toolchain === undefined ? { error: `\`verus --version\` names no toolchain: ${printedTail(lastChars(`${version.stdout}${version.stderr}`.trim(), 300))}` } : { toolchain };
}
/**
 * A note when the crate's own build compiles with another rustc than the one Verus checked the proofs with (its
 * rust-toolchain.toml, or the machine's default toolchain): the compiler is part of what the proofs trust, and the
 * binary that ships is that other compiler's. The expansions are compared with Verus's own Rust either way (see
 * plainExpansion), since what they check is what Verus's cfgs erase, not what two compilers write.
 */
async function toolchainNote(crate, run) {
    const verus = await verusToolchain(run, crate);
    if ("error" in verus)
        return undefined;
    const rustc = async (env) => {
        const out = (await run(["rustc", "-vV"], { cwd: crate, timeoutMs: quickTimeoutMs, ...env === undefined ? {} : { env } })).stdout;
        const release = /^release:\s*(\S+)/m.exec(out)?.[1];
        return release === undefined ? undefined : { release, build: `${release} ${/^commit-hash:\s*(\S+)/m.exec(out)?.[1] ?? ""}` };
    };
    const [own, checked] = [await rustc(), await rustc({ RUSTUP_TOOLCHAIN: verus.toolchain })];
    if (own === undefined || checked === undefined || own.build === checked.build)
        return undefined;
    return `note: the shipped binary is built by rustc ${own.release} while proofs were checked with ${checked.release}; pin ${checked.release} in rust-toolchain.toml to make them the same`;
}
/**
 * The crate's expansions, a plain build's and Verus's own (see expand.ts), compared item by item. Each runs after
 * `cargo clean -p`, since cargo would otherwise find the crate fresh and print nothing; the plain ones in a target
 * directory of their own, so the verifier's build is left as it was. The crate as it ships must expand, so an attribute
 * the build alone applies that doesn't exist fails here. When the crate has build-only attributes its TRUSTED comments
 * name (`buildOnly`, see justify.ts), the plain expansion compared is of a copy of the project with just those attributes
 * removed: it must still hold exactly the verifier's items, so those attributes, which the account lists as trust, are
 * the only difference between what ships and what was verified. Verus's first pass, which still marks every ghost
 * function, names the ones its erased pass leaves as unmarked stubs. For a binary of a package that also has a library
 * (`besideLibrary`), only the binary is compiled again (see forgetBinary).
 */
async function compareExpansions(crate, packageName, flags, run, metadata, buildOnly = [], scope, besideLibrary = false, buildOnlyModules = new Map()) {
    const expand = (where) => plainExpansion(where, packageName, flags, run, metadata, crate);
    const failed = (why) => ({ lines: [`$ cargo rustc -p ${packageName} ${flags.join(" ")} -- -Zunpretty=expanded   (failed)`], problems: [`UNEXPANDED ${packageName} ${flags.join(" ")}: so whether the verifier compiles what the build does is unknown; ${why}`] });
    const shipped = await expand(crate);
    if (shipped.exit_code === 0 && !expansionPrinted(shipped.stdout))
        return failed("the plain build printed no expansion, so there is nothing to compare: cargo may have found the crate fresh");
    if (shipped.exit_code !== 0)
        return failed(`the crate as it ships doesn't expand, so it doesn't build (an attribute the build alone applies that doesn't exist fails here too): ${printedTail(lastChars(shipped.stderr.trim(), 600))}`);
    const build = buildOnly.length ? buildFolders(crate, metadata) : undefined;
    const copy = build === undefined ? undefined : await copyBuild(build);
    try {
        let plain = shipped;
        if (copy !== undefined && build !== undefined) {
            for (const source of new Set(buildOnly.map(found => found.source))) {
                let text = source.text;
                for (const found of buildOnly.filter(entry => entry.source === source).sort((a, b) => b.start - a.start))
                    text = `${text.slice(0, found.start)}${text.slice(found.start, found.end).replace(/[^\n]/g, " ")}${text.slice(found.end)}`;
                await writeFile(copy.at(source.path), text);
            }
            plain = await expand(copy.at(crate));
            if (plain.exit_code === 0 && !expansionPrinted(plain.stdout))
                return failed("the plain build of a copy without the build-only attributes printed no expansion, so there is nothing to compare");
            if (plain.exit_code !== 0)
                return failed(`the expansion of a copy without the build-only attributes failed: ${printedTail(lastChars(plain.stderr.trim(), 600))}`);
        }
        if (!besideLibrary)
            await run(["cargo", "clean", "-p", packageName, "--target-dir", checkedAgain(accountTarget(crate, metadata))], { cwd: crate });
        else {
            // The library is built as it is verified, and only the binary is compiled again.
            await run(["cargo", "verus", "verify", "--target-dir", accountTarget(crate, metadata), "--fwd-verus-args-to", "roots", "-p", packageName, "--lib"], { cwd: crate });
            const forgot = await forgetBinary(checkedAgain(accountTarget(crate, metadata)), packageName, flags[1]);
            if (forgot !== undefined)
                return failed(forgot);
        }
        const verifier = await run(["cargo", "verus", "verify", "--target-dir", accountTarget(crate, metadata), "--fwd-verus-args-to", "roots", "-p", packageName, ...flags, "--", "-Zunpretty=expanded"], { cwd: crate });
        const removed = buildOnly.map(found => `#[${found.attribute}] on ${found.item}`).join(", ");
        const command = `cargo rustc -p ${packageName} ${flags.join(" ")} -- -Zunpretty=expanded${copy === undefined ? "" : `, as it ships and on a copy without the build-only attributes the TRUSTED comments name (${removed})`}, and cargo verus verify -p ${packageName} ${flags.join(" ")} -- -Zunpretty=expanded`;
        const erased = erasedPass(verifier.stdout);
        const first = firstPass(verifier.stdout);
        if (erased === undefined || first === undefined) {
            const problem = `UNEXPANDED ${packageName} ${flags.join(" ")}: so whether the verifier compiles what the build does is unknown; Verus printed no ${erased === undefined ? "expansion with the ghost code erased" : "first pass before it"}: ${printedTail(lastChars(`${verifier.stdout.slice(-300)}${verifier.stderr}`.trim(), 600))}`;
            return { lines: [`$ ${command}   (failed)`], problems: [problem] };
        }
        const plainItems = expandedItems(plain.stdout);
        const verifierItems = expandedItems(erased, undefined, undefined, undefined, { ghostNames: ghostNames(expandedItems(first)) });
        // The full paths of the ghost items verifier-only uses import, which a first comparison collects, and which of them
        // a plain build finds something at too, which no such use may import.
        let ghostScope;
        const imports = [];
        if (scope !== undefined) {
            const imported = new Set();
            const externs = new Set();
            expansionDifferences(plainItems, verifierItems, packageName, true, { ...scope, imported, externs }, scope.crate, { modules: buildOnlyModules, uses: [] });
            const traits = scope.traits ?? new Set();
            // A ghost trait of another crate, which the build keeps, is asked about less strictly only when `::<its crate>`
            // binds the crate Verus's log names so.
            for (const path of imported)
                if (traits.has(path) && path.split("::")[0] !== scope.crate)
                    externs.add(path.split("::")[0]);
            let trusted = new Set();
            if (imported.size || externs.size) {
                const bound = await trustedExterns(packageName, flags, run, metadata, plainItems, externs, scope.edition);
                trusted = bound.trusted;
                imports.push(...bound.lines);
            }
            const found = imported.size ? await resolvingInBuild(crate, packageName, flags, run, metadata, scope.root, scope.crate, [...imported], traits, trusted) : { resolving: new Set(), lines: [] };
            imports.push(...found.lines);
            ghostScope = { ...scope, resolving: found.resolving, externs, trusted };
        }
        const differences = expansionDifferences(plainItems, verifierItems, packageName, true, ghostScope, scope?.crate, { modules: buildOnlyModules, uses: [] });
        return { lines: [`$ ${command}: ${differences.length ? `${differences.length} difference(s)` : `the same items, ghost code, the spec module and its uses aside${copy === undefined ? "" : ", so those attributes are the only difference"}`}`, ...imports], problems: differences };
    }
    finally {
        if (copy !== undefined)
            await copy.remove();
    }
}
/**
 * Which of `paths`, the full paths of ghost items verifier-only uses import (`<crate>::…` for the crate's own, another
 * crate's otherwise), a plain build of the crate finds something else at, in any namespace: rustc's own name resolution,
 * under `cargo check` of a copy of the project whose crate root, `root`, ends with a module of probes, each on a line of
 * its own and with no attribute, which a `#![forbid]` would refuse.
 *
 * A spec or proof function is erased from a plain build, so at such a path the build must find nothing at all
 * (`use <path> as _;` fails, E0432). A trait of `traits`, whose every method is a spec or proof function, stays in the
 * build with no method, in the type namespace, which holds one item a path, so at its path the build must find nothing in
 * the value namespace (`let _ = <path>;` fails, E0423 or E0425) and nothing in the macro namespace (`<path>!{}` fails,
 * E0433). A probe finds nothing only when every error about it is one of those, at the probe's own line and in no macro's
 * expansion: an error inside what a macro expanded to means the macro is there. Any other error, a private item's E0603
 * among them, means the build finds something. rustc names a file from the folder of the crate's workspace
 * (`workspaceRoot`), when that is known.
 *
 * A path of the crate's own is asked as `crate::…` and as another crate's of the same name. When `::<crate>` names a
 * crate (a binary's library of the same name), a trait of `traits` at such a path may be either crate's, so the path
 * must hold nothing at all in either. So must another crate's trait unless the crate's name is one of `trusted`, which
 * bind exactly the crate Verus's log names so (see trustedExterns): the item the build has at the path is then the trait
 * itself. When the check fails elsewhere, every path counts as one the build finds something else at.
 */
async function resolvingInBuild(crate, packageName, flags, run, metadata, root, crateName, paths, traits, trusted) {
    const all = { resolving: new Set(paths) };
    if (root === undefined)
        return { ...all, lines: [`The crate root of ${packageName} ${flags.join(" ")} isn't known, so whether a plain build finds something at ${paths.join(", ")}, which verifier-only uses import, wasn't checked`] };
    const build = buildFolders(crate, metadata);
    const copy = await copyBuild(build);
    try {
        const rootCopy = copy.at(root);
        const where = copy.at(crate);
        const text = await readFile(rootCopy, "utf8");
        const before = text.endsWith("\n") ? text : `${text}\n`;
        const probes = [{ kind: "any", line: `use ::${crateName} as _;` }];
        const asked = (form, kind) => kind === "any" ? `use ${form} as _;` : kind === "value" ? `const _: () = { let _ = ${form}; };` : `${form}!{}`;
        for (const path of paths) {
            const [first, ...rest] = path.split("::");
            const own = first === crateName && rest.length > 0;
            const relaxed = traits.has(path) && (own || trusted.has(first));
            const forms = [...own ? [`crate::${rest.join("::")}`] : [], `::${path}`];
            const kinds = !relaxed ? ["any"] : own ? ["value", "macro", "any"] : ["value", "macro"];
            for (const form of forms)
                for (const kind of kinds)
                    probes.push({ path, own, relaxed, kind, line: asked(form, kind) });
        }
        const missing = { any: ["E0432", "E0433"], value: ["E0423", "E0425", "E0433"], macro: ["E0433"] };
        const firstLine = before.split("\n").length + 2;
        await writeFile(rootCopy, `${before}\nmod __pdd_kit_ghost_imports {\n${probes.map((probe, index) => `    mod p${index} { ${probe.line} }`).join("\n")}\n}\n`);
        const command = ["cargo", "check", "-p", packageName, ...flags, "--message-format=json", "--target-dir", `${accountTarget(crate, metadata)}-plain`];
        const result = await run(command, { cwd: where, env: { RUSTC_BOOTSTRAP: "1" } });
        // Compared without links, which cargo resolves: a temporary folder on macOS is under one.
        const bases = metadata.workspace_root === undefined ? [where, copy.at(build.base)] : [copy.at(metadata.workspace_root)];
        const inRoot = (span) => (isAbsolute(span.file_name) ? [span.file_name] : bases.map(base => resolve(base, span.file_name))).includes(rootCopy);
        // For each probe, whether an error said its name is missing, and whether any other error was about it.
        const said = probes.map(() => ({ missing: false, found: false }));
        let elsewhere = false;
        for (const line of result.stdout.split("\n")) {
            if (!line.startsWith("{"))
                continue;
            let message;
            try {
                message = JSON.parse(line).message;
            }
            catch {
                continue;
            }
            if (message?.level !== "error" || message.spans === undefined)
                continue;
            // The probes an error is about: each line one of its places, its notes' or the macro calls they are in sits on.
            const about = new Set();
            const read = (diagnostic) => {
                for (const first of diagnostic.spans ?? []) {
                    for (let span = first; span; span = span.expansion?.span)
                        if (inRoot(span) && probes[span.line_start - firstLine] !== undefined)
                            about.add(span.line_start - firstLine);
                }
                for (const child of diagnostic.children ?? [])
                    read(child);
            };
            read(message);
            if (!about.size) {
                elsewhere = true;
                continue;
            }
            const primary = message.spans.find(span => span.is_primary);
            for (const index of about) {
                const plain = primary !== undefined && !primary.expansion && inRoot(primary) && primary.line_start - firstLine === index;
                if (plain && missing[probes[index].kind].includes(message.code?.code ?? ""))
                    said[index].missing = true;
                else
                    said[index].found = true;
            }
        }
        const shown = `$ ${command.slice(0, 4 + flags.length).join(" ")}, on a copy whose crate root also asks, in a plain build, what is at the path of each ghost item a verifier-only use imports`;
        if (result.exit_code === null || (result.exit_code !== 0 && elsewhere))
            return { ...all, lines: [`${shown}: it failed elsewhere, so every such path counts as one the build finds something else at: ${printedTail(lastChars(result.stderr.trim(), 600))}`] };
        const absent = (index) => said[index].missing && !said[index].found;
        // `::<crate>` names a crate: the crate's own paths may lead to another crate of its name.
        const twin = !absent(0);
        const resolving = new Set(paths.filter(path => {
            const asks = probes.map((probe, index) => ({ probe, index })).filter(({ probe }) => probe.path === path);
            const strict = asks[0]?.probe.relaxed !== true || (asks[0].probe.own === true && twin);
            return asks.some(({ probe, index }) => (strict ? probe.kind === "any" : probe.kind !== "any") && !absent(index));
        }));
        return { resolving, lines: [`${shown}: the build finds something else at ${resolving.size ? [...resolving].join(", ") : "none of them"}`] };
    }
    finally {
        await copy.remove();
    }
}
/** The source `cargo metadata` gives a package from crates.io. */
const cratesIo = "registry+https://github.com/rust-lang/crates.io-index";
/** The version of vstd from crates.io that the installed `cargo verus new` writes for a new crate, or why there is none. */
async function newCrateVstd(run) {
    const scratch = await mkdtemp(join(tmpdir(), "pdd-kit-verus-new-"));
    try {
        const made = await run(["cargo", "verus", "new", "--lib", "probe"], { cwd: scratch, timeoutMs: quickTimeoutMs });
        const manifest = made.exit_code === 0 ? await readFile(join(scratch, "probe", "Cargo.toml"), "utf8").catch(() => "") : "";
        const version = /^\s*vstd\s*=\s*"=([^"]+)"\s*$/m.exec(manifest)?.[1];
        return version === undefined ? { error: `\`cargo verus new --lib\` wrote no vstd dependency from crates.io (exit ${made.exit_code ?? "none"}): ${printedTail(lastChars(`${manifest}${made.stderr}`.trim(), 300))}` } : { version };
    }
    finally {
        await rm(scratch, { recursive: true, force: true });
    }
}
/**
 * Which of the extern names `names` bind, in a plain build of the target `flags` of the package `packageName`, exactly
 * the crate Verus's log means by that name. The log names another crate's items by its library's name, whatever a
 * manifest calls the dependency, while `::<name>` is the dependency the package's manifest names so (the resolve graph of
 * `metadata`, renames included; a binary also has its package's library) unless an `extern crate … as <name>;` at the
 * crate root of the plain build's expansion (`root`) binds the name to another crate. So a name is trusted only when no
 * such item rebinds it, it binds one package, and that package is the only one of the build graph whose library has the
 * name. vstd must also be the crates.io vstd the installed `cargo verus new` writes, which no path, git source or patch
 * replaces. On edition 2015 none is: `::<name>` is whatever the crate root has by that name, a `use` among them. Each
 * name that isn't trusted has a line saying what it binds.
 */
async function trustedExterns(packageName, flags, run, metadata, root, names, edition) {
    const trusted = new Set();
    const lines = [];
    const library = (entry) => {
        const target = entry.targets?.find(candidate => candidate.kind.some(kind => builtKinds.includes(kind)));
        return target === undefined ? undefined : crateNameOf(target.name);
    };
    const described = (entry) => entry === undefined ? "a package cargo metadata doesn't list" : `${entry.name} ${entry.version ?? ""} from ${entry.source ?? (entry.manifest_path === undefined ? "a path" : printedPath(dirname(entry.manifest_path)))}`;
    const own = metadata.packages.find(entry => entry.name === packageName && metadata.workspace_members?.includes(entry.id ?? ""));
    const node = metadata.resolve?.nodes.find(candidate => candidate.id === own?.id);
    // Every `extern crate X as N;` among the root's items: any item that ends so is one, whatever attributes it has.
    const rebound = new Map();
    for (const item of root) {
        const found = /(?:^|\W)extern crate (?:r#)?(\w+) ?(?:as (?:r#)?(\w+) ?)?;$/.exec(item.key);
        if (found?.[2] !== undefined && found[2] !== found[1])
            rebound.set(found[2], found[1]);
    }
    let vstd;
    for (const name of [...names].sort()) {
        const not = (why) => lines.push(`\`::${name}\` in ${packageName} ${flags.join(" ")} isn't exactly the crate Verus's log names ${name}: ${why}`);
        if (edition === "2015") {
            not("on edition 2015 it is whatever the crate root has by that name");
            continue;
        }
        if (rebound.has(name)) {
            not(`the crate root's \`extern crate ${rebound.get(name)} as ${name};\` binds it`);
            continue;
        }
        const bound = new Set((node?.deps ?? []).filter(dep => dep.name === name && (dep.dep_kinds ?? [{ kind: null }]).some(kind => (kind.kind ?? null) === null)).map(dep => dep.pkg));
        if (flags[0] === "--bin" && own?.id !== undefined && library(own) === name)
            bound.add(own.id);
        if (bound.size !== 1) {
            not(bound.size ? `${bound.size} packages are dependencies of ${packageName} by that name` : `${packageName} has no dependency by that name`);
            continue;
        }
        const entry = metadata.packages.find(candidate => candidate.id === [...bound][0]);
        const named = metadata.packages.filter(candidate => library(candidate) === name);
        if (named.length !== 1 || named[0] !== entry) {
            not(`it binds ${described(entry)}, while ${named.length === 1 ? `the library named ${name} is ${described(named[0])}` : `the libraries of ${named.length} packages are named ${name}`}`);
            continue;
        }
        if (name === "vstd") {
            vstd ??= await newCrateVstd(run);
            if ("error" in vstd) {
                not(`which vstd the installed Verus pairs with is unknown: ${vstd.error}`);
                continue;
            }
            if (entry.name !== "vstd" || entry.source !== cratesIo || entry.version !== vstd.version) {
                not(`it binds ${described(entry)}, not the crates.io vstd ${vstd.version} the installed \`cargo verus new\` writes`);
                continue;
            }
        }
        trusted.add(name);
    }
    return { trusted, lines };
}
/**
 * Makes Cargo compile the binary `binary` of the package `packageName` again in the target directory `target`, and only
 * it: its fingerprint folder, `<profile>/build/<package>/<hash>/fingerprint` as the pinned toolchain's Cargo lays a build
 * out, is removed. `cargo clean -p` would also clean the package's library, which Verus, taking its arguments per
 * package, would then compile only to print its expansion, leaving the binary nothing to link; and a newer time on the
 * binary's file isn't enough where Cargo checks sources by their content.
 *
 * `target` is the account's own: in pdd-kit's per-user state, private to this user (see accountTarget), or in the
 * operator's CARGO_TARGET_DIR, never under a name the checkout controls; on Windows, a folder whose access list is
 * yours alone. Below it, Cargo lays out plain folders, so a
 * link on the way to a fingerprint folder isn't Cargo's. Every fingerprint folder that names the binary is walked
 * before any is removed: when one is reached through a link, nothing is removed, and the problem says where it is.
 */
async function forgetBinary(target, packageName, binary) {
    const fingerprints = [];
    for (const profile of await readdir(target).catch(() => [])) {
        for (const units of [join(target, profile, "build", packageName), join(target, profile, "debug", "build", packageName)]) {
            for (const unit of await readdir(units).catch(() => [])) {
                const dir = join(units, unit, "fingerprint");
                if (!(await readdir(dir).catch(() => [])).includes(`bin-${binary}`))
                    continue;
                const link = linkBelow(target, dir);
                if (link !== undefined)
                    return `the binary ${binary} can't be compiled again for its expansion: its Cargo fingerprint, ${printedPath(dir)}, is reached through the symbolic link ${printedPath(link)}, so nothing was removed`;
                fingerprints.push(dir);
            }
        }
    }
    for (const dir of fingerprints)
        await rm(dir, { recursive: true, force: true });
    return undefined;
}
/**
 * The source item whose expansion holds an unmarked impl, a derive's or a macro's: the region from that item's mark to
 * the next source item's mark in the same module, the impl's module, holds the impl, and the two items are written one
 * after the other in one file. Only items directly in a module count, never one in a body. An impl in no such region,
 * or between marks that aren't neighbours in the source (a mark a macro dropped, or out of order), has none.
 */
function regions(sites, marks, code) {
    // The order of the items written directly in each module of each source file, each with its marker item.
    const order = new Map();
    const lasts = new Map();
    for (const source of new Set(sites.map(site => site.source))) {
        const own = [...sites.entries()].filter(([, site]) => site.source === source && site.kind === "item").sort(([, a], [, b]) => a.at - b.at);
        const places = placesOf(source.code, own.map(([, site]) => site.at));
        for (const [index, site] of own) {
            const file = `${source.path}\0${places.get(site.at).modules.join("::")}`;
            const position = lasts.has(file) ? lasts.get(file) + 1 : 0;
            lasts.set(file, position);
            order.set(index, { file, position });
        }
    }
    const macros = macroDefinitions(code);
    const shown = marks.filter(mark => order.has(mark.index) && !macros.some(macro => macro.start <= mark.at && mark.at < macro.end));
    const places = placesOf(code, shown.map(mark => mark.at));
    // Each module's marker items in the expansion, in order.
    const byModule = new Map();
    for (const mark of shown) {
        const place = places.get(mark.at);
        if (!place.direct)
            continue;
        const module = place.modules.join("::");
        if (!byModule.has(module))
            byModule.set(module, []);
        byModule.get(module).push(mark);
    }
    return (at, modules) => {
        const inModule = byModule.get(modules.join("::")) ?? [];
        let low = 0;
        let high = inModule.length;
        while (low < high) {
            const middle = (low + high) >> 1;
            if (inModule[middle].at < at)
                low = middle + 1;
            else
                high = middle;
        }
        const before = inModule[low - 1];
        if (before === undefined)
            return undefined;
        let after = low;
        while (after < inModule.length && inModule[after].index === before.index)
            after++;
        const own = order.get(before.index);
        const next = inModule[after] === undefined ? undefined : order.get(inModule[after].index);
        if (next === undefined ? own.position !== lasts.get(own.file) : next.file !== own.file || next.position !== own.position + 1)
            return undefined;
        return { source: sites[before.index].source, line: sites[before.index].line, mark: before.at, index: before.index };
    };
}
/** A trait by its last segment with its type arguments, however its path is written: `Clone` for `::core::clone::Clone`. */
const traitKey = (trait) => {
    const path = trait.includes("<") ? trait.slice(0, trait.indexOf("<")) : trait;
    return `${path.split("::").at(-1)}${trait.slice(path.length)}`;
};
/** The full path a type written in the module `module` (`app::handlers`) names, as far as its words tell. */
function typePath(written, module, crateName) {
    const path = withoutGenerics(written).replace(/^&\s*(?:mut\s+)?/, "").replace(/\s+/g, "");
    const segments = path.split("::");
    if (segments[0] === "")
        return rustName(segments.slice(1).join("::"));
    if (segments[0] === "crate")
        return rustName([crateName, ...segments.slice(1)].join("::"));
    let base = module.split("::");
    let at = 0;
    if (segments[0] === "self")
        at = 1;
    while (segments[at] === "super") {
        base = base.slice(0, -1);
        at++;
    }
    return rustName([...base, ...segments.slice(at)].join("::"));
}
/**
 * Each name a `use … as <name>` anywhere in masked Rust `code` gives, with every name it was given for, followed through
 * renames of renames: the only way code gives a trait another name.
 */
function traitRenames(code) {
    const given = new Map();
    for (const use of code.matchAll(/\buse\b([^;]*);/g)) {
        for (const rename of use[1].matchAll(/([A-Za-z_][A-Za-z0-9_]*)\s+as\s+([A-Za-z_][A-Za-z0-9_]*)/g)) {
            if (!given.has(rename[2]))
                given.set(rename[2], new Set());
            given.get(rename[2]).add(rename[1]);
        }
    }
    const names = (name, seen = new Set()) => {
        if (seen.has(name))
            return seen;
        seen.add(name);
        for (const original of given.get(name) ?? [])
            names(original, seen);
        return seen;
    };
    return new Map([...given.keys()].map(name => [name, names(name)]));
}
/** The last place before `at` in `code` that isn't whitespace, or -1. */
function lastNonSpace(code, at) {
    let back = at - 1;
    while (back >= 0 && /\s/.test(code[back]))
        back--;
    return back;
}
/**
 * Where the marker item of each item written directly in a module of `source` goes (`insert`), for the item whose head
 * is at `at`. It goes after the item before it and after any doc comment for the module itself (`//!`, `/*!`) in
 * between, since rustc reads those only before the module's first item. It goes before the item's own outer attributes
 * and `///` docs. An item in a `macro_rules!` body has none.
 */
function itemMarkPlaces(source) {
    const code = source.code;
    const bodies = macroDefinitions(code);
    const heads = itemHeads(code).filter(at => !bodies.some(body => body.start <= at && at < body.end));
    const placed = placesOf(code, heads);
    const moduleDocs = source.comments.filter(comment => /^(?:\/\/!|\/\*!)/.test(comment.text));
    const places = [];
    for (const head of heads) {
        if (!placed.get(head).direct)
            continue;
        // Past the item's outer attributes, and its doc comments, which the masked code holds as spaces.
        let start = head;
        for (;;) {
            const back = lastNonSpace(code, start);
            if (back < 0 || code[back] !== "]")
                break;
            let depth = 0;
            let open = back;
            for (; open >= 0; open--) {
                if (code[open] === "]")
                    depth++;
                else if (code[open] === "[" && --depth === 0)
                    break;
            }
            const hash = lastNonSpace(code, open);
            if (hash < 0 || code[hash] !== "#")
                break;
            start = hash;
        }
        let insert = lastNonSpace(code, start) + 1;
        // The last module doc comment that ends before the item's attributes, in source order: when it starts after the
        // item before it, it is the module's, and the marker follows it.
        let low = 0;
        let high = moduleDocs.length;
        while (low < high) {
            const middle = (low + high) >> 1;
            if (moduleDocs[middle].end <= start)
                low = middle + 1;
            else
                high = middle;
        }
        const last = moduleDocs[low - 1];
        if (last !== undefined && last.start >= insert)
            insert = last.end;
        places.push({ at: head, insert });
    }
    return places;
}
/**
 * Every trait impl one target of the crate compiles, wherever it is written (a module, a function's body, a const
 * block), read from the build's expansion of a copy of the project in which each trait impl and each struct, enum and
 * union written in `sources` carries a mark with a nonce of this run. An impl with no mark is one a macro or a derive
 * wrote; a derive's follows the type it is on. The marks must come back as they went in: any other mark, or one written
 * outside a `macro_rules!` body that the expansion holds more than once, fails; a mark the expansion doesn't hold is an
 * impl the build leaves out (a test module's), or one a macro wrote again without its attributes, which then has no
 * mark and can't be placed. Each `#[automatically_derived]` impl is compared with what rustc's own derive writes for the
 * same type definition, as the build expands it, in a file of its own with nothing imported (referenceDerives); one it
 * equals is the compiler's only when rustc's record of the build's expansions shows the derive that writes it is rustc's
 * built-in one (writtenByBuiltin). `problems` say why, when that record can't be read, no impl is the compiler's.
 */
async function compiledImpls(crate, packageName, crateName, flags, edition, run, metadata, sources, packageDir) {
    const project = projectRootOf(crate);
    const nonce = randomBytes(8).toString("hex");
    // Each trait impl written in the sources carries a mark as an attribute; each item written directly in a module
    // (inside `verus!` too, whose braces hold the module's items) has a marker item of its own before it, after the item
    // before it, which no macro on it, and no cfg, can take away: a macro writes what it writes for an item after the
    // item's marker and before the next item's.
    const sites = [];
    for (const source of sources) {
        const code = source.code;
        const lines = lineIndex(source.text);
        const bodies = macroDefinitions(code);
        const inMacro = (at) => bodies.some(body => body.start <= at && at < body.end);
        const previous = (at) => lastNonSpace(code, at);
        for (const impl of traitImpls(source)) {
            // From `unsafe` or `default` before the `impl`, read backwards a word at a time.
            let at = impl.at;
            for (;;) {
                const back = previous(at);
                const word = wordEndingAt(code, back);
                if (word !== "unsafe" && word !== "default")
                    break;
                at = back + 1 - word.length;
            }
            let open = impl.at;
            while (open < code.length && code[open] !== "{" && code[open] !== ";")
                open++;
            const stop = code[open] === "{" ? closingBracket(code, open) : open + 1;
            sites.push({ kind: "site", source, at, stop, insert: at, line: lines.lineOf(at), end: lines.lineOf(stop), inMacro: inMacro(at) });
        }
        for (const { at, insert } of itemMarkPlaces(source)) {
            const line = lines.lineOf(at);
            sites.push({ kind: "item", source, at, stop: at, insert, line, end: line, inMacro: false });
        }
    }
    const build = buildFolders(crate, metadata);
    const copy = await copyBuild(build);
    try {
        // Each source as the copy holds it: its text there, and the marks put in it, by where in the source each goes.
        const copied = new Map();
        for (const source of new Set(sites.map(site => site.source))) {
            let text = source.text;
            const marks = [];
            // From the end, an impl's own mark before a marker item at one place, so the marker item comes first.
            const own = [...sites.entries()].filter(([, site]) => site.source === source).sort(([, a], [, b]) => b.insert - a.insert || (a.kind === "site" ? -1 : 1));
            for (const [index, site] of own) {
                const mark = site.kind === "site" ? `#[doc = "pdd-kit-site-${nonce}-${index}"] ` : `\n#[doc = "pdd-kit-item-${nonce}-${index}"] const _: () = ();\n`;
                text = `${text.slice(0, site.insert)}${mark}${text.slice(site.insert)}`;
                marks.push({ at: site.insert, length: mark.length });
            }
            await writeFile(copy.at(source.path), text);
            copied.set(copy.at(source.path), { source, text, marks: marks.reverse() });
        }
        const expanded = await plainExpansion(copy.at(crate), packageName, flags, run, metadata, crate);
        if (expanded.exit_code !== 0)
            return { error: printedTail(lastChars(expanded.stderr.trim(), 600)) };
        if (!expansionPrinted(expanded.stdout))
            return { error: "the plain build printed no expansion, so no impl it compiles can be read" };
        const seen = new Map();
        const marks = [];
        for (const match of expanded.stdout.matchAll(/pdd-kit-(?:site|item)-[A-Za-z0-9_-]*/g)) {
            const mark = new RegExp(`^pdd-kit-(site|item)-${nonce}-(\\d+)$`).exec(match[0]);
            if (mark === null || sites[Number(mark[2])]?.kind !== mark[1])
                return { error: `the expansion holds a mark this run didn't write, ${match[0]}, so where each impl is written can't be told` };
            seen.set(Number(mark[2]), (seen.get(Number(mark[2])) ?? 0) + 1);
            if (mark[1] === "item")
                marks.push({ at: match.index, index: Number(mark[2]) });
        }
        // Each mark comes back once at most, but an impl's in a `macro_rules!` body's, once per call.
        for (const [index, count] of seen)
            if (count > 1 && !sites[index].inMacro)
                return { error: `the ${sites[index].kind === "site" ? "impl" : "item"} written at ${printedPath(relative(project, sites[index].source.path))}:${sites[index].line} comes back ${count} times, so where each impl is written can't be told` };
        const text = expanded.stdout;
        const mask = maskRust(text);
        const region = regions(sites, marks, mask.code);
        const given = traitRenames(mask.code);
        const impls = [];
        const derivedOf = new Map();
        const definitionsOf = new Map();
        for (const match of mask.code.matchAll(/(?<![A-Za-z0-9_])(?:struct|enum|union)\s+((?:r#)?[A-Za-z_][A-Za-z0-9_]*)/g)) {
            const name = unraw(match[1]);
            if (!definitionsOf.has(name))
                definitionsOf.set(name, []);
            definitionsOf.get(name).push(match.index);
        }
        const definitionPlaces = placesOf(mask.code, [...definitionsOf.values()].flat());
        for (const impl of implsIn(text, mask)) {
            const parts = implTrait(impl.head);
            const written = implTraitWritten(impl.head);
            if (parts === undefined || written === undefined)
                continue;
            const mark = new RegExp(`#\\[doc = "pdd-kit-site-${nonce}-(\\d+)"\\]`).exec(impl.attributes)?.[1];
            const derived = /#\[automatically_derived\]/.test(impl.attributes);
            const site = mark === undefined ? undefined : sites[Number(mark)];
            const compiled = {
                traits: [...given.get(parts.trait) ?? [parts.trait]].map(rustName), trait: written, self: typePath(parts.self, [crateName, ...impl.modules].join("::"), crateName), unsafe: parts.unsafe, derived,
                // The type as a reader names it: its full path, or as written when it is more than a path (`Box<P>`, `&T`).
                shown: /^[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*$/.test(implSelfWritten(impl.head) ?? "") ? typePath(parts.self, [crateName, ...impl.modules].join("::"), crateName) : implSelfWritten(impl.head),
                methods: impl.bodyAt < 0 ? 0 : functionCount(mask.code, impl.bodyAt, impl.end - 1),
                ...site === undefined ? {} : { site: { index: Number(mark), source: site.source, at: site.at, stop: site.stop, line: site.line, end: site.end, inMacro: site.inMacro } },
            };
            const owner = site === undefined ? region(impl.at, impl.modules) : undefined;
            if (owner !== undefined)
                compiled.region = { source: owner.source, line: owner.line };
            impls.push(compiled);
            // Compared with rustc's own derive only when it can be one: no source wrote its text (it has no mark), the edition
            // isn't 2015 (where `::core` can be the crate's own module), and it sits in the region of the struct, enum or union
            // it is for, defined in the same enclosing brace (no other item of that name can be there), whose source carries a
            // `#[derive(…)]`. Its definition is the last of that name after the region's marker.
            if (!derived || site !== undefined || owner === undefined || edition === "2015")
                continue;
            const name = unraw(withoutGenerics(parts.self).replace(/^&\s*(?:mut\s+)?/, "").trim().split("::").at(-1));
            const found = (definitionsOf.get(name) ?? []).filter(at => at > owner.mark && at < impl.at).at(-1);
            if (found === undefined || definitionPlaces.get(found).enclosing !== impl.enclosing)
                continue;
            const derives = deriveNames(sites[owner.index], name);
            if (!derives.length)
                continue;
            let start = found;
            while (start > 0 && !";{}".includes(mask.code[start - 1]))
                start--;
            let end = found + /^(?:struct|enum|union)\s+(?:r#)?[A-Za-z_][A-Za-z0-9_]*/.exec(mask.code.slice(found))[0].length;
            for (let depth = 0; end < mask.code.length; end++) {
                const char = mask.code[end];
                if (char === "(" || char === "[")
                    depth++;
                else if (char === ")" || char === "]")
                    depth--;
                else if (depth === 0 && char === "{") {
                    end = closingBracket(mask.code, end);
                    break;
                }
                else if (depth === 0 && char === ";") {
                    end++;
                    break;
                }
            }
            const definition = text.slice(start, end);
            if (!derivedOf.has(start))
                derivedOf.set(start, { definition, derives, name, site: sites[owner.index], impls: [] });
            derivedOf.get(start).impls.push({ impl: compiled, text: text.slice(impl.at, impl.end), at: impl.at });
        }
        const types = [...derivedOf.values()];
        const references = await referenceDerives(types.map(({ definition, derives }) => ({ definition, derives })), crate, edition, run);
        if ("error" in references)
            return references;
        for (const [index, { impls: derived }] of types.entries()) {
            const written = references.impls[index];
            for (const { impl, text: implText } of derived) {
                const reference = written.get(traitKey(impl.trait));
                if (reference !== undefined)
                    impl.reference = reference === recordFreeTokens(implText);
            }
        }
        const problems = [];
        // For each impl of a trait rustc's derive writes for its type, rustc's record of the same copy's expansions says
        // which macro wrote it: only one rustc's built-in derive wrote can be the compiler's, and for any other the account
        // names the macro that ran. That record comes with a second expansion of the copy, so each impl is matched with its
        // own in that expansion, in order and token for token, and the credit is decided from that one: its tokens and the
        // macro its `automatically_derived` comes from. When the two expansions don't hold the same derived impls, one for
        // one, none is credited and the account fails.
        const candidates = types.flatMap((type, index) => type.impls.filter(({ impl }) => impl.reference !== undefined).map(entry => ({ type, index, ...entry })));
        if (candidates.length) {
            const recorded = await plainExpansion(copy.at(crate), packageName, flags, run, metadata, crate, expansionRecord);
            const record = recorded.exit_code === 0 ? readHygiene(recorded.stdout) : undefined;
            const derivedHeads = (output, mask) => implsIn(output, mask).filter(head => /#\[automatically_derived\b/.test(head.attributes));
            const compared = derivedHeads(text, mask);
            const recordedHeads = record === undefined ? [] : derivedHeads(recorded.stdout);
            const key = (output, head, read) => `${head.modules.join("::")}\0${implTraitWritten(head.head)}\0${implSelfWritten(head.head)}\0${read(output.slice(head.at, head.end))}`;
            const same = record !== undefined && compared.length === recordedHeads.length && compared.every((head, index) => key(text, head, part => recordFreeTokens(part)) === key(recorded.stdout, recordedHeads[index], part => recordFreeTokens(part)));
            const why = recorded.exit_code !== 0 ? `rustc stopped: ${printedTail(lastChars(recorded.stderr.trim(), 600))}`
                : record === undefined ? "rustc printed no record of its expansions that reads as one"
                    : !same ? "the expansion rustc recorded doesn't hold the derived impls the account compared, one for one and token for token"
                        : references.writers === undefined ? `rustc's record of its own derives in a file with nothing imported can't be read: ${references.unread}`
                            : undefined;
            if (why !== undefined)
                problems.push(`UNREAD ${packageName} ${flags.join(" ")}: which macro wrote each derived impl is unknown, so none is trusted as the compiler's: ${why}`);
            // Each impl compared, by where it is, with its own in the expansion rustc recorded.
            const recordedOf = new Map();
            if (why === undefined)
                for (const [index, head] of compared.entries())
                    recordedOf.set(head.at, recordedHeads[index]);
            const proven = writtenByBuiltin(record, copy.at(crate), copied, packageDir);
            for (const { type, index, impl, at } of candidates) {
                const writer = references.writers?.[index]?.get(traitKey(impl.trait));
                const own = recordedOf.get(at);
                // The evidence comes from the one expansion rustc recorded: the impl there is what the built-in writes, token for
                // token, and the macro that wrote it, from its own `automatically_derived`.
                impl.builtin = why !== undefined ? { refused: why }
                    : writer === undefined || own === undefined ? { refused: "rustc's record doesn't say which of its derives writes it" }
                        : impl.reference === true && recordFreeTokens(recorded.stdout.slice(own.at, own.end)) !== references.impls[index].get(traitKey(impl.trait)) ? { refused: "the impl in the expansion rustc recorded isn't what rustc's built-in derive writes, token for token" }
                            : proven(type.site, type.name, writer, derivingExpansion(own.attributes, record));
            }
        }
        return { impls, problems };
    }
    finally {
        await copy.remove();
    }
}
/**
 * The derives the source writes on the struct, enum or union `name` that the item `site` is: each entry of each
 * `#[derive(…)]` of its attributes, with where it is written, and none when the item isn't that type.
 */
function deriveEntriesOf(site, name) {
    const code = site.source.code;
    let at = site.at;
    const space = () => { while (at < code.length && /\s/.test(code[at]))
        at++; };
    // A word, a raw identifier's `r#` included.
    const word = () => {
        const start = at;
        if (code.startsWith("r#", at))
            at += 2;
        while (at < code.length && /[A-Za-z0-9_]/.test(code[at]))
            at++;
        return code.slice(start, at);
    };
    let keyword = word();
    if (keyword === "pub") {
        space();
        if (code[at] === "(")
            at = closingBracket(code, at);
        space();
        keyword = word();
    }
    space();
    if (!["struct", "enum", "union"].includes(keyword) || unraw(word()) !== unraw(name))
        return [];
    return deriveEntries(code, site.insert, site.at);
}
/** An identifier without its raw prefix: rustc prints `r#Name` as `Name` where `Name` isn't a keyword, and `r#type` as written. */
const unraw = (name) => name.replace(/^r#/, "");
/**
 * The names of the derives the source writes on the type `name` that the item `site` is (see deriveEntriesOf), a bare
 * one or one under `core::` or `std::` by its last segment. Another path names a proc macro's derive, never rustc's.
 */
function deriveNames(site, name) {
    const names = deriveEntriesOf(site, name).map(entry => entry.path.replace(/^::/, "").split("::")).filter(segments => segments.length === 1 || segments[0] === "core" || segments[0] === "std").map(segments => segments.at(-1));
    return [...new Set(names.filter(Boolean))];
}
/**
 * What rustc's own derive writes for each type definition in `types`, by the trait each impl is of (as written, with its
 * type arguments), in tokens: each definition, as the build expanded it, goes in a module of its own in a file with
 * nothing imported, under `#[derive(…)]` with the names of the traits its impls are of, which rustc expands as the
 * build did (the same toolchain, Verus's, as plainExpansion uses, run in the crate's folder, and edition; the definition
 * already has its cfgs applied).
 * A name rustc has no derive of (a byproduct such as `StructuralPartialEq`, or a proc macro's) is left out, and rustc's
 * own derives write what they write beside it. Names that don't resolve in the file (the definition's field types) don't
 * stop the expansion. Each impl is held as its tokens, its literals as written (see recordFreeTokens). `writers` says, by the same trait, which of rustc's derives wrote each impl, read
 * from rustc's record of the same file's expansions; when that record can't be read, `unread` says why.
 */
async function referenceDerives(types, crate, edition, run) {
    if (!types.length)
        return { impls: [], writers: [] };
    const scratch = await mkdtemp(join(tmpdir(), "pdd-kit-verus-derive-"));
    const verus = await verusToolchain(run, crate);
    const env = { RUSTC_BOOTSTRAP: "1", ..."toolchain" in verus ? { RUSTUP_TOOLCHAIN: verus.toolchain } : {} };
    try {
        let refused = new Set();
        for (let attempt = 0; attempt < 2; attempt++) {
            const file = types.map((type, index) => `mod pdd_kit_reference_${index} {\n#[derive(${type.derives.filter(name => !refused.has(name)).join(", ")})]\n${type.definition}\n}\n`).join("\n");
            await writeFile(join(scratch, "reference.rs"), file);
            const expand = (print) => run(["rustc", "--edition", edition, "--crate-type", "lib", "--crate-name", "pdd_kit_reference", ...print, join(scratch, "reference.rs")], { cwd: crate, timeoutMs: quickTimeoutMs, env });
            const expanded = await expand(["-Zunpretty=expanded"]);
            if (!expansionPrinted(expanded.stdout))
                return { error: `rustc printed no expansion of the reference derives: ${printedTail(lastChars(expanded.stderr.trim(), 600))}` };
            const unknown = new Set([...expanded.stderr.matchAll(/cannot find derive macro `([A-Za-z_][A-Za-z0-9_]*)`/g)].map(match => match[1]));
            if (unknown.size && attempt === 0) {
                refused = unknown;
                continue;
            }
            const impls = types.map(() => new Map());
            const mask = maskRust(expanded.stdout);
            for (const impl of implsIn(expanded.stdout, mask)) {
                const index = /^pdd_kit_reference_(\d+)$/.exec(impl.modules[0] ?? "")?.[1];
                const trait = implTraitWritten(impl.head);
                if (index === undefined || trait === undefined || !/#\[automatically_derived\]/.test(impl.attributes))
                    continue;
                impls[Number(index)].set(traitKey(trait), recordFreeTokens(expanded.stdout.slice(impl.at, impl.end)));
            }
            // The same file again, with rustc's record of its expansions: the derive each impl's `automatically_derived` comes from.
            const recorded = await expand(expansionRecord);
            const record = readHygiene(recorded.stdout);
            if (record === undefined)
                return { impls, unread: `rustc printed no record of them: ${printedTail(lastChars(recorded.stderr.trim(), 600))}` };
            const writers = types.map(() => new Map());
            for (const impl of implsIn(recorded.stdout)) {
                const index = /^pdd_kit_reference_(\d+)$/.exec(impl.modules[0] ?? "")?.[1];
                const trait = implTraitWritten(impl.head);
                const derive = derivingExpansion(impl.attributes, record);
                const attribute = derive?.parent === undefined ? undefined : record.expansions[derive.parent];
                if (index === undefined || trait === undefined || derive?.kind !== "Derive" || derive.macro === undefined || attribute?.kind !== "Attr" || attribute.macro === undefined)
                    continue;
                writers[Number(index)].set(traitKey(trait), { name: derive.name, identity: derive.macro.identity, path: derive.macro.path, attribute: attribute.macro.identity });
            }
            return { impls, writers };
        }
        return { error: "rustc's derives couldn't be expanded" };
    }
    finally {
        await rm(scratch, { recursive: true, force: true });
    }
}
/**
 * Whether the macro that wrote a derived impl (`producer`, from rustc's record of an expansion of the copy, see
 * compiledImpls) is rustc's built-in derive, written on the type itself: for the type `name` that the item `site` is,
 * and the derive of rustc's that writes the impl's trait in the reference file (`writer`), the producer must be a
 * derive rustc ran from the very place in the source of an entry of the type's `#[derive(…)]` by that name, written
 * there as rustc ran it, the macro rustc means by that name where nothing is imported, under the `derive` attribute it
 * means there, invoked from around the entry; and no other attribute macro ran from a place around that entry. So a
 * derive of that name imported from elsewhere (`use other::Clone;`), one defined in the crate, another of rustc's
 * renamed to it, a `derive` attribute of another macro's (even one that hands rustc's built-in its tokens placed where
 * the code wrote them), and a derive a `macro_rules!` body writes are never the built-in. The record names places in
 * the copy (`copied`, by each file's path there, from `copyCrate`, the crate's own folder there), which are read back
 * as places in the sources through the marks the copy put in each. It says the derive's place, named from
 * `packageDir`, and the built-in's path, or why the producer isn't the built-in.
 */
function writtenByBuiltin(record, copyCrate, copied, packageDir) {
    const indexes = new Map();
    /** The copied file rustc names `file`: as given when absolute, else below the crate's folder in the copy or a folder above it. */
    const copiedFile = (file) => {
        if (isAbsolute(file))
            return copied.has(file) ? file : undefined;
        for (let at = copyCrate;; at = dirname(at)) {
            if (copied.has(join(at, file)))
                return join(at, file);
            if (at === dirname(at))
                return undefined;
        }
    };
    /**
     * Where in the sources an expansion was invoked: the source, and the offsets there of the first and the past-last
     * character, read from the copy's place by taking away the marks put before it; none when it is in no copied file or
     * in a mark.
     */
    const placeOf = (expansion) => {
        const call = expansion?.call;
        const path = call === undefined ? undefined : copiedFile(call.file);
        if (call === undefined || path === undefined)
            return undefined;
        const file = copied.get(path);
        if (!indexes.has(path))
            indexes.set(path, { offsetOf: lineIndex(file.text).offsetOf, back: unmarkedOffset(file.marks) });
        const { offsetOf, back } = indexes.get(path);
        const [from, to] = [offsetOf(...call.from), offsetOf(...call.to)];
        const start = from < 0 ? undefined : back(from);
        const end = to < 1 ? undefined : back(to - 1);
        return start === undefined || end === undefined ? undefined : { source: file.source, start, end: end + 1, root: call.root };
    };
    // Each attribute macro rustc ran from a place in the sources, to find those of another macro around a derive.
    const attributeMacros = aroundIndex((record?.expansions ?? []).flatMap(expansion => {
        const place = expansion?.kind === "Attr" && expansion.call?.root ? placeOf(expansion) : undefined;
        return place === undefined ? [] : [{ file: place.source.path, start: place.start, end: place.end, value: expansion }];
    }), expansion => expansion.macro?.identity);
    const sourceLines = new Map();
    return (site, name, writer, producer) => {
        if (!sourceLines.has(site.source))
            sourceLines.set(site.source, lineIndex(site.source.text));
        const lines = sourceLines.get(site.source);
        const where = (entry) => `#[derive(${printedPath(entry.path)})] at ${printedPath(relative(packageDir, site.source.path).split(sep).join("/"))}:${lines.lineOf(entry.start)}`;
        const named = deriveEntriesOf(site, name).filter(entry => entry.name === writer.name);
        // Another attribute macro around a derive of that name could hand rustc's built-in derive tokens placed where the
        // code wrote the derive, and so pass for it.
        for (const entry of named) {
            const other = attributeMacros(site.source.path, entry.start, entry.end, writer.attribute);
            if (other !== undefined)
                return { refused: `the attribute written around ${where(entry)} ran ${printedPath(other.value.macro === undefined ? "no macro rustc found" : other.value.macro.path)}, not rustc's built-in derive` };
        }
        if (producer === undefined || producer.kind !== "Derive")
            return { refused: producer === undefined ? "rustc's record doesn't say which macro wrote it" : `rustc's record shows ${printedPath(producer.macro === undefined ? "a macro" : producer.macro.path)} wrote it, not a derive` };
        const at = placeOf(producer);
        const entry = at === undefined || at.source !== site.source ? undefined : named.find(found => found.start === at.start && found.end === at.end);
        if (entry === undefined)
            return { refused: `rustc's record shows the derive ${producer.name} that wrote it isn't a #[derive(${writer.name})] the type's source writes${at?.root === false ? ", as a macro wrote it" : ""}` };
        if (!at.root)
            return { refused: `rustc's record shows a macro wrote ${where(entry)}` };
        if (producer.name !== entry.path || producer.macro?.identity !== writer.identity)
            return { refused: `rustc ran ${printedPath(producer.macro === undefined ? "no macro it found" : producer.macro.path)} for ${where(entry)}, not its built-in ${printedPath(writer.path)}` };
        const attribute = producer.parent === undefined ? undefined : record?.expansions[producer.parent];
        const around = placeOf(attribute);
        if (attribute?.kind !== "Attr" || attribute.macro?.identity !== writer.attribute || around === undefined || !around.root || around.source !== site.source || around.start > entry.start || entry.end > around.end) {
            return { refused: `the derive attribute that ran ${where(entry)} is ${printedPath(attribute?.macro === undefined ? "no macro rustc found" : attribute.macro.path)}${attribute?.macro?.identity === writer.attribute ? " invoked from another place" : ""}, not rustc's built-in derive written there` };
        }
        return { derive: `#[derive(${entry.path})]`, macro: writer.path, source: site.source, line: lines.lineOf(entry.start) };
    };
}
/** Whether masked Rust `code` holds an attribute that applies `lang = …`, each attribute read to its closing bracket. */
function langAttribute(code) {
    for (let at = code.indexOf("#"); at >= 0; at = code.indexOf("#", at + 1)) {
        let open = at + 1;
        while (/\s/.test(code[open] ?? ""))
            open++;
        if (code[open] !== "[")
            continue;
        const close = closingBracket(code, open);
        if (/\blang\s*=/.test(code.slice(open, close)))
            return true;
        at = close - 1;
    }
    return false;
}
/**
 * The traits rustc uses on its own, read from the standard library's source of the toolchain Verus runs on (rust-src,
 * which setup installs): each trait that carries a `#[lang = …]` item, on itself or on one of its methods, and each auto
 * trait. Code reaches their impls without naming them (an operator, a `for`, an `.await`, a drop, a thread), so an impl
 * of one that Verus doesn't check is trust. Read once per run; why it can't be read when it can't.
 */
const rustcTraits = new Map();
async function langTraits(run, cwd) {
    const verus = await verusToolchain(run, cwd);
    if ("error" in verus)
        return verus;
    const { toolchain } = verus;
    if (!rustcTraits.has(toolchain))
        rustcTraits.set(toolchain, (async () => {
            const printed = await run(["rustc", "--print", "sysroot"], { cwd, timeoutMs: quickTimeoutMs, env: { RUSTUP_TOOLCHAIN: toolchain } });
            const sysroot = printed.stdout.trim();
            if (printed.exit_code !== 0 || !isAbsolute(sysroot))
                return { error: `\`rustc --print sysroot\` for ${toolchain} exits ${printed.exit_code ?? "with no code"} and prints ${JSON.stringify(sysroot)}, not a folder: ${printedTail(lastChars(printed.stderr.trim(), 300))}` };
            const library = join(sysroot, "lib", "rustlib", "src", "rust", "library");
            const crates = await Promise.all(["core", "alloc", "std"].map(async (crate) => ({ crate, files: await rustSources(join(library, crate, "src")) })));
            const empty = crates.filter(entry => !entry.files.length).map(entry => entry.crate);
            if (empty.length)
                return { error: `the standard library's source of ${toolchain} (${empty.join(", ")}) isn't installed in ${printedPath(library)}: run \`rustup component add rust-src --toolchain ${toolchain}\`` };
            const files = crates.flatMap(entry => entry.files);
            const traits = new Set();
            const found = new Map();
            for (const file of files) {
                const text = await readFile(file, "utf8");
                if (!/\btrait\b/.test(text))
                    continue;
                const { code } = maskRust(text);
                for (const match of code.matchAll(/\b(auto\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)\b[^;{]*\{/g)) {
                    const open = match.index + match[0].length - 1;
                    const body = code.slice(open, closingBracket(code, open));
                    // The trait's own attributes: what lies between the item before it (or the block it opens) and the keyword,
                    // comments and literals blanked, so a brace or a semicolon there is code.
                    const before = code.slice(0, match.index);
                    const attributes = before.slice(Math.max(before.lastIndexOf(";"), before.lastIndexOf("}"), before.lastIndexOf("{")) + 1);
                    // `#[lang = …]`, or a `cfg_attr` that applies it, on the trait or on one of its items.
                    if (match[1] !== undefined || langAttribute(attributes) || langAttribute(body)) {
                        traits.add(rustName(match[2]));
                        const crate = relative(library, file).split(sep)[0];
                        const counts = found.get(crate) ?? { lang: 0, auto: 0 };
                        if (match[1] !== undefined)
                            counts.auto++;
                        else
                            counts.lang++;
                        found.set(crate, counts);
                    }
                }
            }
            // A whole source has lang-item and auto traits in core, and lang-item or auto traits in std: one that hasn't is cut short.
            const core = found.get("core");
            if (!core?.lang || !core.auto || !(found.get("std")?.lang || found.get("std")?.auto))
                return { error: `the standard library's source in ${printedPath(library)} has ${core?.lang ?? 0} lang-item and ${core?.auto ?? 0} auto trait(s) in core and ${(found.get("std")?.lang ?? 0) + (found.get("std")?.auto ?? 0)} in std, so it isn't whole, and the traits rustc uses on its own can't be told: run \`rustup component add rust-src --toolchain ${toolchain}\` again` };
            return traits;
        })());
    return rustcTraits.get(toolchain);
}
/** The place of offset `at` of `text`. */
const placeOf = (text, at) => {
    const lineStart = text.lastIndexOf("\n", at - 1) + 1;
    return { line: lineOf(text, at), column: Array.from(text.slice(lineStart, at)).length + 1 };
};
/** Whether place `a` comes at or before place `b`. */
const atOrBefore = (a, b) => a.line < b.line || (a.line === b.line && a.column <= b.column);
/**
 * The refuted proof-oriented tests in `text`, and each spelling of one the checks don't read. A refuted test is a test
 * function gated by exactly `#[cfg(pdd_refute = <literal>)]` (or `#[r#cfg(…)]`), one equality and nothing else: a `fn`
 * whose outer attributes, in any order, are that one and `#[test]` among others. Under `--cfg pdd_refute="<name>"` only
 * the items so gated change, so a verification error inside one is that test's. Its item runs from its first outer
 * attribute to its body's closing brace. The literal is read as rustc reads it, with comments allowed between `=` and it:
 * a plain string gives what is between its quotes, and a raw string (`r"…"`, `r#"…"#`) what is between its delimiters;
 * anything else (an escape, another kind of literal) is given as written, so refuteNameProblem refuses it. Every other
 * `pdd_refute = <string>` in the code is a spelling the checks don't read, given back so it is refused rather than left
 * out: in a cfg predicate of any other shape (`all(…)`, `not(…)`), on an item that isn't a test function, in a
 * `#[cfg_attr]`, an inner `#![cfg]`, a `cfg!` or another macro. A `pdd_refute` set to anything else (a
 * `let pdd_refute = …`) is code.
 */
function refutedItems(text) {
    const { code, literals } = maskRust(text);
    const outer = attributes(code).filter(attribute => !/^#\s*!/.test(code.slice(attribute.start, attribute.end)));
    /** The outer attributes around `attribute` that stand together before one item, only blanks between them. */
    const group = (attribute) => {
        const members = [attribute];
        for (let at = outer.indexOf(attribute); at > 0 && !code.slice(outer[at - 1].end, outer[at].start).trim(); at--)
            members.unshift(outer[at - 1]);
        for (let at = outer.indexOf(attribute); at < outer.length - 1 && !code.slice(outer[at].end, outer[at + 1].start).trim(); at++)
            members.push(outer[at + 1]);
        return members;
    };
    const items = [];
    const unsupported = [];
    const refuse = (at, written, why) => unsupported.push(`line ${lineOf(text, at)}: pdd_refute = ${written} ${why}, where the checks don't read it: write #[cfg(pdd_refute = "<name>")] and #[test] on the refuted test function itself`);
    for (const match of code.matchAll(/\bpdd_refute\s*=/g)) {
        const after = match.index + match[0].length;
        const literal = literals.find(entry => entry.start >= after);
        const written = literal === undefined || code.slice(after, literal.start).trim() ? undefined : text.slice(literal.start, literal.end);
        const gate = outer.find(attribute => attribute.start <= match.index && match.index < attribute.end && /^\s*(?:r#)?cfg\s*\(/.test(attribute.inner));
        if (gate === undefined) {
            if (written !== undefined && /^[bc]?r?#*"/.test(written))
                refuse(match.index, written, "outside an outer #[cfg(…)] attribute");
            continue;
        }
        const shown = written ?? text.slice(after, text.indexOf("\n", after) < 0 ? text.length : text.indexOf("\n", after)).trim();
        // The predicate is this one equality: with the literal blanked, nothing but `cfg(pdd_refute =` and `)`.
        if (written === undefined || !/^\s*(?:r#)?cfg\s*\(\s*pdd_refute\s*=\s*\)\s*$/.test(gate.inner)) {
            refuse(match.index, shown, "in a cfg predicate that isn't the single equality");
            continue;
        }
        const members = group(gate);
        const last = members[members.length - 1];
        const head = /^\s*(?:pub(?:\s*\([^)]*\))?\s+)?(?:(?:const|async|unsafe|extern(?:\s*"[^"]*")?|exec|proof|spec|open|closed|default)\s+)*fn\b/.exec(code.slice(last.end));
        const open = head === null ? -1 : code.indexOf("{", last.end + head[0].length);
        if (head === null || open < 0 || !members.some(attribute => /^\s*test\s*$/.test(attribute.inner))) {
            refuse(match.index, shown, "on an item that isn't a #[test] function");
            continue;
        }
        const raw = /^r(#*)"([^]*)"\1$/.exec(written);
        const plain = /^"([^"\\]*)"$/.exec(written);
        // The function's name is a Rust identifier, which may be any Unicode one (`fn vérifier`).
        const fn = /^\s*(?:r#)?([\p{XID_Start}_]\p{XID_Continue}*)/u.exec(code.slice(last.end + head[0].length))?.[1] ?? "";
        items.push({ name: raw?.[2] ?? plain?.[1] ?? written, fn, start: placeOf(text, members[0].start), end: placeOf(text, closingBracket(code, open) - 1) });
    }
    return { items, unsupported };
}
/** Whether two Rust identifiers are one, as rustc reads them: in Unicode's NFC form. */
const sameIdentifier = (a, b) => a.normalize("NFC") === b.normalize("NFC");
/**
 * What one run of a refuted test, enabled alone in one test target (`at`), came to. Each outcome is bound to the
 * package, the target and the test's own item (`items`, from its first attribute to its closing brace):
 * - Rejected only when all of these hold: the run failed (1 to 125); the Verus document of the target's crate (its
 *   functions named `<crate>::…`) counts an error and no VIR error; and a diagnostic of that package and cargo target,
 *   at the error level, has a primary span whose file, from the workspace root, is the item's file, and whose every
 *   character lies inside the item.
 * - Verified when the run exits 0, that document counts no error, and the one function the run's VIR log declares inside
 *   the item, in its file and named as the test's function, is among the document's functions: the contract allows the
 *   answer the test rules out.
 * - Absent when the run exits 0 with no error and its VIR log declares no such function: the target doesn't compile the
 *   test, so its run says nothing of it.
 * - Interrupted when the run couldn't run (126, 127) or a signal ended it: it judged nothing.
 * Anything else can't be told to be the test's own outcome: output the runner cut short or that can't be read, no VIR
 * log to tell which function is the test, two such functions, a VIR error, an error elsewhere.
 */
function judgeRefute(run, at, items) {
    const { read, exitCode } = run;
    if (exitCode === null || exitCode >= 126)
        return { verdict: "interrupted", why: exitCode === null ? "the run was stopped by a signal" : `the run exited ${exitCode}, a program that couldn't run` };
    if (run.truncated)
        return { verdict: "unattributed", why: "the runner cut its output short, so it can't be read whole" };
    if (!read.complete)
        return { verdict: "unattributed", why: "its output holds records that can't be read, each shown as UNREAD" };
    const { crate } = at;
    if (at.shared)
        return { verdict: "unattributed", why: `the run also builds another target of the package whose crate is ${crate}, and Verus's results name a crate, so this target's can't be told apart` };
    const documents = read.records.documents.filter(document => document.functions.some(name => name.startsWith(`${crate}::`)));
    if (documents.length !== 1)
        return { verdict: "unattributed", why: documents.length ? `Verus wrote ${documents.length} results for ${crate}` : `Verus wrote no results for ${crate}` };
    const document = documents[0];
    if (document.virError)
        return { verdict: "unattributed", why: "Verus stopped at a VIR error" };
    if (exitCode === 0 && document.errors !== 0)
        return { verdict: "unattributed", why: `the run exits 0 with ${document.errors} error(s)` };
    if (exitCode === 0) {
        if (run.functions === undefined) {
            return { verdict: "unattributed", why: run.logRefused
                    ? "the pinned Verus stops with no results when asked for a VIR log of this run (its log can't print some names, such as a non-ASCII identifier), so which of its functions is the test can't be told"
                    : "Verus wrote no VIR log that can be read, so which of its functions is the test can't be told" };
        }
        const declared = run.functions.filter(fn => fn.name.startsWith(`${crate}::`) && items.some(item => sameIdentifier(fn.name.split("::").at(-1), item.fn)
            && resolve(at.workspace, fn.file) === item.file && atOrBefore(item.start, fn) && atOrBefore(fn, item.end)));
        if (!declared.length)
            return { verdict: "absent", why: `Verus's VIR log for ${crate} declares no function of the test, so this target doesn't compile it` };
        if (declared.length > 1)
            return { verdict: "unattributed", why: `Verus's VIR log for ${crate} declares ${declared.length} functions of the test's name inside it` };
        const own = declared[0].name;
        return document.functions.includes(own) ? { verdict: "verified", why: "Verus verifies it" } : { verdict: "unattributed", why: `Verus's results for ${crate} don't list ${own}` };
    }
    if (document.errors === 0)
        return { verdict: "unattributed", why: `the run exits ${exitCode} with no verification error` };
    if (at.packageId === undefined)
        return { verdict: "unattributed", why: "cargo metadata gives the package no id, so its diagnostics can't be told from another package's" };
    const inside = read.records.diagnostics.some(diagnostic => diagnostic.level === "error" && diagnostic.packageId === at.packageId && diagnostic.target.name === at.target.name && diagnostic.target.kind.join() === at.target.kind.join()
        && diagnostic.spans.some(span => span.primary && items.some(item => resolve(at.workspace, span.file) === item.file
            && atOrBefore(item.start, { line: span.lineStart, column: span.columnStart }) && atOrBefore({ line: span.lineEnd, column: span.columnEnd }, item.end))));
    return inside ? { verdict: "rejected", why: "Verus rejects it, as it must" } : { verdict: "unattributed", why: `${document.errors} verification error(s), none of them inside the refuted test` };
}
/**
 * The test targets of a package whose refuted tests Verus runs, one at a time: its library's and each binary's unit
 * tests, and each integration test. `shared` is whether the run builds another target of the package whose crate has the
 * same name: a binary's or an integration test's run also builds the library, and an integration test's builds each
 * binary, and Verus's results name a crate, never a target, so those of two crates of one name can't be told apart.
 */
function refuteTargets(entry) {
    const isLib = (target) => target.kind.some(kind => kind !== "bin" && builtKinds.includes(kind));
    const all = entry.targets ?? [];
    const sharedWith = (target, kinds) => all.some(other => other !== target && kinds(other) && crateNameOf(other.name) === crateNameOf(target.name));
    return [...all]
        .sort((a, b) => Number(isLib(b)) - Number(isLib(a)))
        .flatMap(target => isLib(target) ? [{ target, crate: crateNameOf(target.name), flags: ["--lib", "--profile", "test"], shared: false }]
        : target.kind.includes("bin") ? [{ target, crate: crateNameOf(target.name), flags: ["--bin", target.name, "--profile", "test"], shared: sharedWith(target, isLib) }]
            : target.kind.includes("test") ? [{ target, crate: crateNameOf(target.name), flags: ["--test", target.name], shared: sharedWith(target, other => isLib(other) || other.kind.includes("bin")) }] : []);
}
/**
 * The order of what a refuted test's runs came to, best first: a later one is what the test came to over all its runs.
 * A target that doesn't compile the test says nothing of it, so a test every target leaves out can't be judged.
 */
const verdictOrder = ["rejected", "absent", "interrupted", "unattributed", "verified"];
/**
 * Each refuted test of `items` enabled alone in each test target of the package `entry` at `crate`, until one target's
 * run rejects it (judgeRefute): its lines and problems as the account prints them, and what the runs came to over all
 * the tests: refuted when Verus rejected each; else verified when it verified one in a target that compiles it; else
 * unattributed when one's failure can't be told to be its own, or no target compiles one; else interrupted. A test runs
 * first in the target whose root file holds it, where it is compiled, then in each other target in refuteTargets'
 * order; the order changes only how many runs it takes, since the first rejection ends the test's runs and the other
 * outcomes count by verdictOrder whatever their order. `targetDir`, when given, is where cargo builds, cleaned of the
 * package before each run; else cargo builds where its environment says.
 */
async function refuteRuns(ledger, crate, entry, items, run, workspace, show, targetDir) {
    const lines = [];
    const problems = [];
    let outcome = "rejected";
    const targets = refuteTargets(entry);
    lines.push(...refutedObligations(ledger, items, show));
    for (const name of [...new Set(items.map(item => item.name))].sort()) {
        const unusable = refuteNameProblem(name);
        if (unusable !== undefined) {
            problems.push(unusable);
            if (verdictOrder.indexOf("unattributed") > verdictOrder.indexOf(outcome))
                outcome = "unattributed";
            continue;
        }
        // Under --cfg pdd_refute="<name>" every item so gated changes: a name on two tests can't tell whose error it is.
        const named = items.filter(item => item.name === name);
        if (named.length > 1) {
            problems.push(`REFUTE NAME "${name}" names ${named.length} refuted tests (${named.map(item => `${printedPath(relative(crate, item.file))} line ${item.start.line}`).join(", ")}): give each its own name, so Verus's error can be told to be one test's`);
            if (verdictOrder.indexOf("unattributed") > verdictOrder.indexOf(outcome))
                outcome = "unattributed";
            continue;
        }
        const key = refuteKey(show(named[0].file), name);
        const reported = [];
        /** The runs whose output wasn't read whole (a record that can't be read, or cut short): with one, no outcome of the test's runs is taken as whole. */
        const partialRuns = [];
        let found;
        const holdsTest = (entry) => entry.target.src_path !== undefined && named.some(item => resolve(entry.target.src_path) === item.file);
        for (const { target, crate: crateName, flags, shared } of [...targets.filter(holdsTest), ...targets.filter(entry => !holdsTest(entry))]) {
            const dir = targetDir === undefined ? [] : ["--target-dir", targetDir];
            // In the C locale, as the reader reads what the tools print.
            const verify = async (verusArgs, functions) => {
                if (targetDir !== undefined)
                    await run(["cargo", "clean", "-p", entry.name, "--target-dir", checkedAgain(targetDir)], { cwd: crate });
                const result = await run(["cargo", "verus", "verify", ...dir, "--fwd-verus-args-to", "roots", "-p", entry.name, ...flags, "--message-format=json", "--", "--cfg", `pdd_refute="${name}"`, "--output-json", ...verusArgs], { cwd: crate, env: { LC_ALL: "C" } });
                // Each record of its output the reader can't read is the ledger's, a line of its own, never dropped or folded.
                const read = ledger.readWhole(readVerusRun(result.stdout), `${flags.join(" ")} run of ${name}`, lines);
                return { read, truncated: result.stdout_truncated === true, exitCode: result.exit_code, functions: await functions?.() };
            };
            /** The run with a VIR log of its own, which tells which function is the test. */
            const logged = async () => {
                const logs = await mkdtemp(join(tmpdir(), "pdd-kit-verus-refute-"));
                try {
                    return await verify(["--log", "vir", "--log-dir", logs], () => readFile(join(logs, "crate.vir"), "utf8")
                        .then(text => readVirLog(text).functions.map(fn => ({ name: friendlyName(fn.path), file: fn.span.file, line: fn.span.line, column: fn.span.column ?? 1 })))
                        .catch(() => undefined));
                }
                finally {
                    await rm(logs, { recursive: true, force: true });
                }
            };
            // A run whose output held a record the reader can't read (an UNREAD line, from the ledger), or that the runner cut
            // short (an INCOMPLETE line), wasn't read whole.
            const unread = (run) => {
                if (run.truncated)
                    lines.push(ledger.incomplete(`INCOMPLETE ${flags.join(" ")} run of ${name}: the runner cut its output short, so it wasn't read whole`));
                if (!run.read.complete || run.truncated)
                    partialRuns.push(flags.join(" "));
            };
            let ran = await logged();
            unread(ran);
            // The pinned Verus's VIR printer stops on a name it can't print (a non-ASCII identifier) before it verifies
            // anything: the run fails with no log and no verification error counted. It runs once more without the log: its
            // error spans still tell a rejection, and a clean run is then one no function can be told to be the test of.
            const counted = ran.read.records.documents.some(document => document.errors > 0 && document.functions.some(fn => fn.startsWith(`${crateName}::`)));
            if (ran.functions === undefined && !counted && !ran.truncated && ran.exitCode !== null && ran.exitCode > 0 && ran.exitCode < 126) {
                ran = { ...await verify([]), logRefused: true };
                unread(ran);
            }
            const verdict = judgeRefute(ran, { packageId: entry.id, target, crate: crateName, workspace, shared }, named);
            if (verdict.verdict === "rejected") {
                found = "rejected";
                break;
            }
            reported.push(`${flags.join(" ")}: ${verdict.why}`);
            if (found === undefined || verdictOrder.indexOf(verdict.verdict) > verdictOrder.indexOf(found))
                found = verdict.verdict;
        }
        // A rejection in one target doesn't make up for a run whose output couldn't be read whole: the test isn't refuted,
        // as its UNREAD and INCOMPLETE lines already fail the account.
        // Only Verus's rejection of a test whose runs were read whole is its evidence; without it, its obligation counts.
        if (found === "rejected" && partialRuns.length) {
            lines.push(`NOT REFUTED ${name}: Verus rejects it inside the test, but the output of its ${partialRuns.join(", ")} run couldn't be read whole (an UNREAD or INCOMPLETE line above), so its runs weren't read whole`);
            found = "unattributed";
        }
        else if (found === "rejected") {
            ledger.evidence("refuted", key, `Verus rejects it inside the test`);
            lines.push(`refuted    ${name}  (Verus rejects it, as it must)`);
        }
        else
            lines.push(`NOT REFUTED ${name}: with --cfg pdd_refute="${name}" Verus rejects it inside the test in no test target (${reported.join("; ") || "the package has none"}), so the contract allows the answer this test was written to rule out, or its failure can't be told to be the test's`);
        const came = found === undefined || found === "absent" ? "unattributed" : found;
        if (verdictOrder.indexOf(came) > verdictOrder.indexOf(outcome))
            outcome = came;
    }
    return { lines, problems, outcome: outcome === "rejected" ? "refuted" : outcome };
}
/** A refuted test's key: its file, as the account shows it, and its name, which only it has in the crate (refuteRuns refuses two). */
const refuteKey = (file, name) => `${file}::${name}`;
/**
 * The obligations of a crate's refuted tests (`items`): each test the checks can run, its name a Rust identifier that
 * only it has, is an obligation of its file, as the account shows it (`show`), keyed by refuteKey, which only Verus's
 * rejection inside the test, in runs read whole, is evidence of (refuteRuns). Each file that holds a refuted test is a
 * source of the account; one whose tests are all refused by name counts as no obligation came from it. Gives back the
 * lines to print.
 */
function refutedObligations(ledger, items, show) {
    const lines = [];
    for (const file of [...new Set(items.map(item => item.file))].sort())
        ledger.source(show(file));
    for (const name of [...new Set(items.map(item => item.name))].sort()) {
        const named = items.filter(item => item.name === name);
        if (refuteNameProblem(name) !== undefined || named.length > 1)
            continue;
        const from = show(named[0].file);
        const unknown = ledger.obligation(from, "refuted", refuteKey(from, name), `${from}:${named[0].start.line}`);
        if (unknown !== undefined)
            lines.push(unknown);
    }
    return lines;
}
/**
 * Why Verus can't be run with the refuted test `name` (a `pdd_refute = "<name>"`), or undefined when it can: the name is
 * a Rust identifier, ASCII letters, digits and _, not starting with a digit, so `--cfg pdd_refute="<name>"` reads it as
 * written, as one argument or one shell word.
 */
const refuteNameProblem = (name) => /^[A-Za-z_][A-Za-z0-9_]*$/.test(name) ? undefined
    : `REFUTE NAME ${JSON.stringify(name)}: a refuted test's name in #[cfg(pdd_refute = "<name>")] must be a Rust identifier (ASCII letters, digits and _, not starting with a digit), so Verus reads --cfg pdd_refute="<name>" as written: rename it`;
/**
 * Each proof-oriented test of the crate (a `#[test]` the verifier proves, marked `pdd_spot`) verified in every test
 * target the package has (its library's and each binary's unit tests, `--profile test`, and each integration test),
 * one at a time with `--log vir`, so the trust items in test code join the account and an `assume` there fails it as
 * anywhere; and each refuted one (`#[cfg(pdd_refute = "<name>")]`, off by default) enabled alone, which Verus must
 * reject in some test target: a refuted test that verifies means the contract allows an answer it was meant to rule out.
 */
async function proofTests(ledger, crate, entry, sources, run, verusVersion, metadata, show) {
    const packageName = entry.name;
    const refuted = sources.map(source => ({ source, ...refutedItems(source.text) }));
    const unsupported = refuted.flatMap(({ source, unsupported: lines }) => lines.map(line => `REFUTE FORM ${printedPath(source.path)} ${line}`));
    const gated = refuted.flatMap(({ source, items: found }) => found.map(item => ({ ...item, file: source.path })));
    const refutes = [...new Set(gated.map(item => item.name))].sort();
    if (!refutes.length && !unsupported.length && !sources.some(source => /\bpdd_spot\b/.test(source.text)))
        return { lines: [], problems: [], items: [], complete: true, verified: [] };
    const isLib = (target) => target.kind.some(kind => kind !== "bin" && builtKinds.includes(kind));
    const testTargets = [...entry.targets ?? []]
        .sort((a, b) => Number(isLib(b)) - Number(isLib(a)))
        .flatMap(target => isLib(target) ? [{ name: crateNameOf(target.name), flags: ["--lib", "--profile", "test"] }]
        : target.kind.includes("bin") ? [{ name: crateNameOf(target.name), flags: ["--bin", target.name, "--profile", "test"] }]
            : target.kind.includes("test") ? [{ name: crateNameOf(target.name), flags: ["--test", target.name] }] : []);
    const lines = [];
    const problems = [...unsupported];
    const items = [];
    /** Each function whose body a test target's run checked, with no error and its log read: its file, read from the crate, where it starts, and its name. */
    const verified = [];
    let complete = true;
    for (const { name, flags } of testTargets) {
        // Each test build's run is a target that must verify too: its crate verified whole, whatever SPOT it holds.
        const label = `${packageName} ${flags.join(" ")}`;
        const unknownTarget = targetObligation(ledger, label);
        if (unknownTarget !== undefined)
            lines.push(unknownTarget);
        const account = settled(ledger, await targetAccount(crate, packageName, name, flags, run, verusVersion, accountTarget(crate, metadata), [], projectRootOf(crate), metadata));
        lines.push(...account.lines);
        problems.push(...account.problems ?? []);
        if (account.items === undefined)
            complete = false;
        else
            items.push(...account.items);
        // A run that shows each crate it builds verified whole (see verifiedWhole) shows the bodies its log says Verus checked
        // verified. Each function's name is as Rust code names it: Verus's path may add a disambiguator (`vdis%1%spot_x`).
        if (verifiedWhole(account, flags, entry)) {
            ledger.evidence("verified", label, `Verus's run of ${label}`);
            for (const fn of account.checked ?? []) {
                const file = resolveFile(fn.file, crate, projectRootOf(crate));
                if (file !== undefined)
                    verified.push({ ...fn, file });
            }
        }
        if (account.exit !== 0 || account.errors !== 0)
            problems.push(`SPOTS FAIL ${packageName} ${flags.join(" ")}: with its tests compiled, the crate doesn't verify, so a proof-oriented test's answer doesn't follow from the contracts: ${printedTail(lastChars(account.output.trim(), 800))}`);
    }
    if (gated.length) {
        const refuted = await refuteRuns(ledger, crate, entry, gated, run, metadata.workspace_root ?? crate, show, accountTarget(crate, metadata));
        lines.push(...refuted.lines);
        problems.push(...refuted.problems);
    }
    return { lines, problems, items, complete, verified };
}
/**
 * The proof-oriented tests the sources mark, each a function whose doc comment opens `/// pdd_spot`: the file, the
 * function's name and the line its doc comment is on; or, for a mark with no function after it, that line, `refused`.
 */
function spotsIn(source) {
    const spots = [];
    // The code with each attribute blanked, nested brackets and all: only attributes, other comments and a function's
    // qualifiers stand between the mark and its function.
    // In UTF-16 code units, as the attribute ranges and comment offsets count; only the column is counted in characters.
    const blank = source.code.split("");
    for (const attribute of attributes(source.code))
        blank.fill(" ", attribute.start, attribute.end);
    const code = blank.join("");
    for (const comment of source.comments) {
        if (!/^\/\/\/\s*pdd_spot\b/.test(comment.text.trim()))
            continue;
        // A function's head as refutedItems reads one, its name any Unicode identifier, raw (`r#type`) or not.
        const fn = /^(\s*)(?:(pub(?:\s*\([^)]*\))?)\s+)?((?:(?:const|async|unsafe|extern(?:\s*"[^"]*")?|exec|proof|spec|open|closed|default)\s+)*)fn\s+(?:r#)?([\p{XID_Start}_]\p{XID_Continue}*)/u.exec(code.slice(comment.end));
        if (fn === null)
            spots.push({ refused: comment.line });
        else {
            // Where its declaration starts, past its attributes, as Verus's log places a function: at its visibility; with none,
            // at its first Rust qualifier (const, async, unsafe, extern, default), or at `fn`, past Verus's own exec, proof,
            // spec, open or closed. Its line, and its column in characters from 1.
            const rust = /\b(?:const|async|unsafe|extern|default)\b/.exec(fn[3]);
            const start = comment.end + fn[1].length + (fn[2] !== undefined ? 0 : rust !== null ? rust.index : fn[3].length);
            const before = source.text.slice(0, start).split("\n");
            spots.push({ file: source.path, name: fn[4].normalize("NFC"), line: comment.line, at: { line: before.length, column: [...before.at(-1)].length + 1 } });
        }
    }
    return spots;
}
/** A SPOT's key: its file, the line and column its declaration starts at, and its name, so no other item of its file can stand for it. */
const spotKey = (file, line, column, name) => `${file}:${line}:${column}::${name}`;
/**
 * The obligations of the proof-oriented tests in a package's sources: each SPOT, keyed by its file, as the account
 * shows it, the line and column its declaration starts at and its name (see spotKey), which only a test target's run
 * that checked its body, with no error and its log read, is evidence of. A SPOT no test target compiles, or one outside
 * verus!, which Verus never verifies, stays unproved. Each file that marks one is a source of the account. Gives back
 * the lines to print, and the keys of the SPOTs.
 */
function spotObligations(ledger, sources, show) {
    const lines = [];
    const keys = new Set();
    for (const source of sources) {
        const spots = spotsIn(source);
        // Each file by its path from the crate, with `/` between names on every system, as the account shows it.
        const from = show(source.path);
        if (spots.length)
            ledger.source(from);
        for (const spot of spots) {
            if ("refused" in spot) {
                lines.push(ledger.refusal(`SPOT FORM  ${from}:${spot.refused}  a /// pdd_spot doc line that no function follows, so no proof-oriented test is there for Verus to verify`));
                continue;
            }
            const key = spotKey(show(spot.file), spot.at.line, spot.at.column, spot.name);
            keys.add(key);
            const unknown = ledger.obligation(from, "spot", key, `${show(spot.file)}:${spot.line}`);
            if (unknown !== undefined)
                lines.push(unknown);
        }
    }
    return { lines, keys };
}
/** The `-C` keys of rustflags that change only how code is generated or which warnings rustc gives, never what it compiles. */
const codegenKeys = new Set(["target-cpu", "opt-level", "debuginfo", "codegen-units", "split-debuginfo", "strip", "force-frame-pointers", "incremental", "lto"]);
/**
 * The keys of a cargo profile that change only how code is generated, as {@link codegenKeys} does, and `overflow-checks`
 * when it keeps them on: any other (`panic`, `rpath`, `debug-assertions`, overflow checks off) changes how the code runs.
 */
const profileKeys = new Set(["inherits", "opt-level", "debug", "split-debuginfo", "strip", "codegen-units", "incremental", "lto", "trim-paths"]);
/**
 * Whether a link argument only picks a standard linker or one of its plain options: any other can put other code in the
 * shipped binary at link time (`-Wl,--wrap=f`, `--defsym`, a linker script, an object or an archive on the link line).
 */
const plainLinkArg = (arg) => /^(?:-fuse-ld=(?:lld|mold|gold|bfd)|-Wl,-O1|-Wl,--as-needed|-Wl,-z,(?:relro|now)|-Wl,--compress-debug-sections=[a-z-]+|-Wl,--build-id(?:=[a-z0-9]+)?)$/.test(arg);
/** Whether a linker is a standard one named bare, as PATH finds it, and no path to a program of the project's or anyone's. */
const plainLinker = (linker) => /^(?:cc|gcc|clang(?:-\d+)?|ld\.lld|mold|lld-link|rust-lld|link)(?:\.exe)?$/i.test(linker);
/**
 * The programs the build runs by their names, which PATH finds: cargo, rustup and the toolchain it proxies, a C compiler
 * and the linker (the default `cc` or `link.exe`, a configured one, the `ld.<name>` of `-fuse-ld`), and Verus, its
 * driver and its solver.
 */
const toolchainProgram = /^(?:cc|c\+\+|gcc|g\+\+|clang(?:\+\+)?(?:-\d+)?|ld(?:\..+)?|lld(?:-link)?|ld64\.lld|mold|collect2|as|ar|link|rust-lld|cargo(?:-.+)?|rustc|rustdoc|rustup|verus|rust_verify|z3)$/i;
/**
 * Why the rustflags `flags` can make rustc compile other code than cargo metadata shows, each flag that can, named with
 * where it was set (`where`, given the flag's index), or nothing when every one is a lint flag (`-D`, `-W`, `-A`, `-F`,
 * `--cap-lints`), a `-C` key that changes only code generation (`target_cpu` as `target-cpu`), or a plain link argument
 * or linker (see plainLinkArg, plainLinker).
 */
function rustflagProblems(flags, where, label = "CONFIG") {
    const problems = [];
    let first = 0;
    const refuse = (flag, why) => problems.push(`BUILD ${label} ${where(first)}: \`${flag}\` ${why}, so what Verus checked may not be what rustc builds or what ships`);
    for (let at = 0; at < flags.length; at++) {
        first = at;
        const flag = flags[at];
        const lint = /^(?:-[DWAF]|--(?:deny|warn|allow|forbid|cap-lints))(=?)(.*)$/.exec(flag);
        if (lint) {
            if (lint[1] === "" && lint[2] === "")
                at++;
            continue;
        }
        const codegen = /^(?:-C|--codegen)(=?)(.*)$/.exec(flag);
        if (codegen === null) {
            // An option given its value as the next word, `--cfg evil` or `-L dir`, is one flag.
            const shown = /^(?:-[A-Za-z]|--[a-z-]+)$/.test(flag) && flags[at + 1] !== undefined && !flags[at + 1].startsWith("-") ? `${flag} ${flags[++at]}` : flag;
            refuse(shown, /^--extern|^-L|^--sysroot|^--cfg|^-Z/.test(flag) ? "hands rustc a crate, a search path, a standard library, a cfg or an unstable option cargo metadata doesn't show" : "is a flag that can change what rustc compiles");
            continue;
        }
        const option = codegen[1] === "" && codegen[2] === "" ? flags[++at] ?? "" : codegen[2];
        const [written, value = ""] = option.split(/=(.*)/s);
        const key = written.replaceAll("_", "-");
        if (codegenKeys.has(key))
            continue;
        if (key === "link-arg" && plainLinkArg(value))
            continue;
        if (key === "link-args" && value.split(/\s+/).filter(Boolean).every(plainLinkArg))
            continue;
        if (key === "linker" && plainLinker(value))
            continue;
        refuse(`-C ${option}`, key === "link-arg" || key === "link-args" ? "can put other code in the binary at link time" : key === "linker" ? "links with a program other than a standard linker" : "changes what rustc compiles, or how it behaves at run time");
    }
    return problems;
}
/**
 * The variables the account's own commands take from the caller's environment, and nothing more: where the user's home
 * and Rust's homes are and which of its toolchains runs (RUSTUP_TOOLCHAIN, as the build that ships runs it; buildConfigProblems
 * checks where it really is), the locale, the temporary folder, Windows' own, and the network's (a proxy, certificates, a
 * registry's token), which change no byte of a locked crate. PATH is rebuilt and VERUS_Z3_PATH set (see buildEnvironment).
 */
const passedVariables = /^(?:HOME|USER|LOGNAME|USERNAME|LANG|TMPDIR|TMP|TEMP|SystemRoot|SYSTEMROOT|SystemDrive|windir|ComSpec|USERPROFILE|HOMEDRIVE|HOMEPATH|APPDATA|LOCALAPPDATA|ProgramData|ProgramFiles|ProgramFiles\(x86\)|ProgramW6432|CommonProgramFiles|NUMBER_OF_PROCESSORS|PROCESSOR_ARCHITECTURE|OS|HTTPS?_PROXY|https?_proxy|NO_PROXY|no_proxy|SSL_CERT_FILE|SSL_CERT_DIR|SSH_AUTH_SOCK|CARGO_HOME|RUSTUP_HOME|RUSTUP_TOOLCHAIN|CARGO_REGISTRY_TOKEN|CARGO_REGISTRIES_[A-Z0-9_]+_TOKEN|CARGO_(?:HTTP|NET)_[A-Z0-9_]+)$/;
function rustToolchainReady(home, toolchain) {
    const root = join(home, "toolchains", toolchain);
    return !root.includes(delimiter) && ["cargo", "rustc", "rustdoc"].every(name => onPath(name, { PATH: join(root, "bin") }) !== undefined)
        && ["core", "std"].every(name => existsSync(join(root, "lib", "rustlib", "src", "rust", "library", name, "src", "lib.rs")));
}
function archivedRust(dir, toolchain) {
    const bin = join(dir, "bin");
    const home = join(dir, "rustup");
    try {
        const build = JSON.parse(readFileSync(join(dir, "pdd-kit-build.json"), "utf8"));
        if (build.tool !== "rust" || build.platform !== hostPlatform() || build.version !== toolchain.split("-")[0])
            return undefined;
        if (!rustToolchainReady(home, toolchain) || !["rustup", "cargo", "rustc", "rustdoc"].every(name => onPath(name, { PATH: bin }) !== undefined))
            return undefined;
        return { bin, env: { RUSTUP_HOME: home, RUSTUP_TOOLCHAIN: toolchain, RUSTUP_AUTO_INSTALL: "0" } };
    }
    catch {
        return undefined;
    }
}
/**
 * The environment a crate's account runs in, and what in the caller's environment `env` would make the build that ships
 * there other than what Verus checked (see the trust boundary at the top of this module). `env` in the result is the
 * whole environment of every command the account runs (see accountRunner): only {@link passedVariables}; PATH with only
 * the caller's folders that are trusted (trustedFolders), never one in the project or the
 * temporary folder (`untrusted`, where committed files and a run's own copies are); and VERUS_Z3_PATH naming the Z3
 * beside the Verus that PATH finds, the real program with its links followed. So nothing else the caller has (a Z3 of its
 * own, a loader, compiler or linker search path, flags, a program of its own) reaches cargo, rustc, Verus, Z3 or the
 * linker. The problems are what the build that ships, in the caller's environment, would run otherwise: each program it
 * runs by name (see toolchainProgram) that the caller's PATH finds, with its links followed, outside the trusted folders,
 * or in a folder of the project or the temporary folder, as the folder PATH names or the program it links to, with no
 * exemption; CARGO_HOME or RUSTUP_HOME in the project; a VERUS_Z3_PATH naming another Z3; and each variable that hands
 * rustc, a C compiler, the linker or the loader other code, flags or programs.
 */
function buildEnvironment(crate, verusVersion, env = process.env, platform = process.platform) {
    const problems = [];
    const refused = [];
    const lines = [];
    const windows = platform === "win32";
    // The caller's temporary folder, as os.tmpdir() reads it from the environment.
    const temporary = (windows ? env.TEMP || env.TMP : env.TMPDIR || env.TMP || env.TEMP) || tmpdir();
    const untrusted = [...new Set([projectRootOf(crate), crate, temporary].map(realPath))];
    const inside = (folder) => under(folder, untrusted);
    const trusted = trustedFolders(env, platform).filter(folder => !inside(folder));
    const isTrusted = (file) => under(file, trusted) && !inside(file);
    const tools = env.PDD_KIT_TOOLS_HOME?.trim() || join(env.HOME || env.USERPROFILE || homedir(), ".pdd-kit", "tools");
    const release = realPath(join(tools, "verus", verusVersion, ".verus", `verus-${verusBundleName(platform)}`));
    const rust = isTrusted(release) ? accountRust(tools, release) : undefined;
    if (rust && !inside(rust.bin) && !inside(rust.env.RUSTUP_HOME))
        trusted.push(rust.bin, rust.env.RUSTUP_HOME);
    const pathName = Object.keys(env).find(name => name.toUpperCase() === "PATH") ?? "PATH";
    const entries = (env[pathName] ?? "").split(delimiter);
    // Each program the build runs by name, as each program that starts one finds it. On POSIX every one of them (execvp,
    // posix_spawnp, Rust's Command, Node's child_process, a shell) runs the first executable file of that name on PATH. On
    // Windows they don't agree: Rust's Command takes `<name>.exe` only, cmd and PowerShell take PATHEXT's extensions in its
    // order (PowerShell `.ps1` too), Node's child_process `.com` or `.exe`, and cmd and Node look in the current folder,
    // the crate's, before PATH. So on Windows every file any of them could take there is held to it, wherever on PATH.
    const fix = (folder) => `install it under ${trusted.map(printedPath).join(", ")}, or take ${printedPath(folder)} off PATH`;
    // On Windows cmd and Node look in the current folder, the crate's, before PATH: what is there runs whatever PATH says.
    const inCrate = (program, found, as) => `BUILD ENV PATH: ${program} is ${printedPath(found)}${as}, in the crate's own folder, which cmd and Node search before PATH on Windows, so the build that ships here may not be what Verus checked: remove it from the crate's folder`;
    const seen = new Set();
    const kept = [];
    const reported = new Set();
    for (const entry of windows ? [undefined, ...entries] : entries) {
        // An empty or relative entry is the current folder's, the crate's; on Windows the crate's is searched first.
        const folder = entry === undefined ? crate : entry && isAbsolute(entry) ? entry : resolve(crate, entry || ".");
        const named = entry || "the empty entry";
        const real = realPath(folder);
        // Where the folder really is: the account runs its commands in several folders, where a relative entry, or one a link
        // leads elsewhere later, would name another.
        if (entry !== undefined && isTrusted(real))
            kept.push(real);
        for (const { name, program: written } of programsIn(folder, env, platform)) {
            // Windows compares names without case. Elsewhere a filesystem may too (macOS's APFS as it comes), and what a folder
            // holds can't be asked which, since the folder may be the attacker's: so a name in any case is the program's, in a
            // folder that isn't trusted (refusing one that nothing runs costs a rename), and in a trusted one, where a name in
            // another case runs only where the filesystem ignores case, it is held to where it really is, apart from the order.
            const program = written.toLowerCase();
            const variant = !windows && written !== program && isTrusted(real);
            if (!toolchainProgram.test(program) || (!windows && !variant && seen.has(program)))
                continue;
            const file = join(folder, name);
            const found = realPath(file);
            if (!existsSync(found) || !statSync(found).isFile())
                continue;
            if (!windows) {
                // A file it can't execute is skipped, and the next one on PATH runs.
                try {
                    accessSync(file, constants.X_OK);
                }
                catch {
                    continue;
                }
                if (!variant)
                    seen.add(program);
            }
            const as = found === file ? "" : ` (${printedPath(file)})`;
            // The folder PATH names and the program it gives, each where it really is: a link elsewhere is as trusted as the
            // folder it sits in, which can point it at anything later, and the account's own PATH keeps only trusted folders.
            const problem = entry === undefined ? inCrate(program, found, as)
                : inside(real) || inside(found) ? `BUILD ENV PATH: ${program} is ${printedPath(found)}${as}, in a folder of the project or the temporary folder, so the build that ships here may not be what Verus checked: ${fix(named)}`
                    : !isTrusted(real) || !isTrusted(found) ? `BUILD ENV PATH: ${program} is ${printedPath(found)}${as}, outside the folders the system, the Rust toolchain and PDD Kit install programs in, so the build that ships here may not be what Verus checked: ${fix(named)}`
                        : undefined;
            if (problem !== undefined && !reported.has(problem)) {
                reported.add(problem);
                problems.push(problem);
                if (entry !== undefined && /^verus(?:\.exe)?$/i.test(program))
                    refused.push({ found, file, reason: inside(real) || inside(found) ? "in a folder of the project or the temporary folder" : "outside the folders the system, the Rust toolchain and PDD Kit install programs in" });
            }
        }
    }
    // Whether a program `folder` gives that a lookup would run, the first time its name appears (`taken`), really is
    // somewhere not trusted. Each name as written: a lookup that keeps case runs the first file of exactly that name, and
    // one that doesn't may run any of them, so each is held to it the first time it appears. On Windows, where a starter
    // may take any of a name's files, every one of them is.
    // Verus starts the programs beside its own root itself, never through PATH: rust_verify, and z3 and cvc5 unless
    // VERUS_Z3_PATH and VERUS_CVC5_PATH name others (source/verus/src/main.rs at the pinned release). Its root is the folder
    // of the program as it runs, after one link followed as it follows one (a relative one from the working folder, the
    // crate's), and, to hold every reading to it, the folder it really is in.
    const besideVerus = (file) => {
        const roots = new Set([dirname(realPath(file))]);
        try {
            if (lstatSync(file).isSymbolicLink()) {
                const target = readlinkSync(file);
                roots.add(dirname(isAbsolute(target) ? target : resolve(crate, target)));
                roots.add(dirname(resolve(dirname(file), target)));
            }
        }
        catch {
            // Not a link it can read: its real folder is the root.
        }
        return [...roots].flatMap(root => ["rust_verify", "z3", "cvc5"].map(name => join(root, windows ? `${name}.exe` : name)));
    };
    // Every program of the folder is looked at, so a Verus whose own rust_verify, z3 or cvc5 isn't trusted is refused even
    // when another program before it in the folder already isn't trusted.
    const runsUntrusted = (folder, taken) => programsIn(folder, env, platform).map(({ name, program: written }) => {
        if (!toolchainProgram.test(written.toLowerCase()) || (!windows && taken.has(written)))
            return false;
        const file = join(folder, name);
        const found = realPath(file);
        if (!existsSync(found) || !statSync(found).isFile())
            return false;
        if (!windows) {
            try {
                accessSync(file, constants.X_OK);
            }
            catch {
                return false;
            }
            taken.add(written);
        }
        if (!isTrusted(found))
            return true;
        // A Verus whose own rust_verify, z3 or cvc5 isn't trusted is as untrusted as they are: it would start them itself.
        if (written.toLowerCase() !== "verus")
            return false;
        const beside = besideVerus(file).find(path => existsSync(path) && !isTrusted(realPath(path)));
        if (beside === undefined)
            return false;
        const real = realPath(beside);
        const problem = `BUILD ENV PATH: verus is ${printedPath(found)}${found === file ? "" : ` (${printedPath(file)})`}, whose ${printedPath(basename(beside))} beside it, ${printedPath(real)}, is ${inside(real) ? "in a folder of the project or the temporary folder" : "outside the folders the system, the Rust toolchain and PDD Kit install programs in"}, so the build that ships here may not be what Verus checked: install Verus in pdd-kit's tools folder with its own ${printedPath(basename(beside))}`;
        if (!problems.includes(problem)) {
            problems.push(problem);
            refused.push({ found, file, reason: `whose ${printedPath(basename(beside))} beside it, ${printedPath(real)}, is ${inside(real) ? "in a folder of the project or the temporary folder" : "outside the folders the system, the Rust toolchain and PDD Kit install programs in"}` });
        }
        return true;
    }).some(Boolean);
    // Fail closed: a trusted folder holding a program the account's own PATH would run that really is somewhere not trusted
    // (a link into the project, say) leaves that PATH, and what PATH runs is found again, so no command the account runs
    // ever starts a program that isn't trusted, even before the refusal above fails the account.
    for (let dropped = true; dropped;) {
        dropped = false;
        const taken = new Set();
        for (const folder of kept) {
            if (!runsUntrusted(folder, taken))
                continue;
            kept.splice(kept.indexOf(folder), 1);
            dropped = true;
            break;
        }
    }
    const clean = {};
    for (const [name, value] of Object.entries(env))
        if (value !== undefined && passedVariables.test(name))
            clean[name] = value;
    const hostPath = kept.join(delimiter);
    const hostRust = env.RUSTUP_HOME || env.RUSTUP_TOOLCHAIN || (hostPath && ["cargo", "rustc", "rustup"].some(name => onPath(name, { PATH: hostPath }, platform)));
    if (rust && !hostRust && isTrusted(rust.env.RUSTUP_HOME) && [rust.bin, rust.toolchainBin].every(folder => isTrusted(folder) && !runsUntrusted(folder, new Set()))) {
        kept.unshift(rust.bin);
        Object.assign(clean, rust.env);
    }
    // With no verus on that PATH, the pinned release in pdd-kit's tools folder, where pdd-kit's own install and the documented
    // one put it, goes first on it when it really is in a trusted folder and every program in it is: so neither a CI job nor
    // a shell has to put it on PATH, and nothing from it runs before that is known.
    if (onPath("verus", { PATH: kept.join(delimiter), PATHEXT: cleanPathExtensions }, platform) === undefined) {
        if (existsSync(release) && statSync(release).isDirectory() && isTrusted(release) && !runsUntrusted(release, new Set()))
            kept.unshift(release);
    }
    // The Verus the account runs, the first on its own PATH as Rust's Command finds it, and the Z3 beside the real program.
    const verus = onPath("verus", { PATH: kept.join(delimiter), PATHEXT: cleanPathExtensions }, platform);
    const z3 = verus === undefined ? undefined : join(dirname(verus), windows ? "z3.exe" : "z3");
    const beside = z3 !== undefined && existsSync(z3) ? realPath(z3) : undefined;
    // The Z3 is run by name too, through VERUS_Z3_PATH: it is held to the same folders as every other program.
    if (beside !== undefined && !isTrusted(beside))
        problems.push(`BUILD ENV z3: the Z3 beside ${printedPath(verus)}, ${printedPath(beside)}, is ${inside(beside) ? "in a folder of the project or the temporary folder" : "outside the folders the system, the Rust toolchain and PDD Kit install programs in"}, so the account doesn't run Verus with it: install Verus in pdd-kit's tools folder with its own Z3`);
    const bundled = beside !== undefined && isTrusted(beside) ? beside : undefined;
    const variable = (name) => env[name] === undefined || env[name] === "" ? undefined : env[name];
    if (variable("VERUS_Z3_PATH") !== undefined && realPath(variable("VERUS_Z3_PATH")) !== bundled)
        problems.push(`BUILD ENV VERUS_Z3_PATH=${printedPath(variable("VERUS_Z3_PATH"))} isn't the Z3 of the Verus on PATH${bundled === undefined ? "" : `, ${printedPath(bundled)}`}: the account checks with that one, and anything else this environment runs Verus with may answer otherwise`);
    for (const name of ["CARGO_HOME", "RUSTUP_HOME"])
        if (variable(name) !== undefined && inside(realPath(variable(name))))
            problems.push(`BUILD ENV ${name}=${printedPath(variable(name))} is a folder of the project or the temporary folder, whose configuration, crates or toolchains a committed file can be`);
    for (const [name, value] of Object.entries(env)) {
        if (value === undefined || value === "")
            continue;
        const refuse = (why) => problems.push(`BUILD ENV ${name}=${printedPath(value)}: ${why}, so the build that ships here may not be what Verus checked`);
        if (["RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "CARGO_BUILD_RUSTC", "CARGO_BUILD_RUSTC_WRAPPER", "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER"].includes(name))
            refuse("cargo runs it in place of rustc or around it");
        else if (name === "CARGO_ENCODED_RUSTFLAGS")
            problems.push(...rustflagProblems(value.split("\x1f"), () => name, "ENV"));
        else if (name === "RUSTFLAGS" || name === "CARGO_BUILD_RUSTFLAGS" || /^CARGO_(?:TARGET|PROFILE|HOST)_.*RUSTFLAGS$/.test(name))
            problems.push(...rustflagProblems(value.split(/\s+/).filter(Boolean), () => name, "ENV"));
        else if (/^CARGO_(?:TARGET_.+|HOST)_LINKER$/.test(name)) {
            if (!plainLinker(value))
                refuse("links with a program other than a standard linker");
        }
        else if (/^CARGO_TARGET_.+_RUNNER$/.test(name))
            lines.push(`note: ${name}=${printedPath(value)} runs the built binaries; it changes nothing that is built`);
        else if (/^CARGO_PROFILE_[A-Z0-9_]+_(?:PANIC|RPATH|DEBUG_ASSERTIONS)$/.test(name) || (/^CARGO_PROFILE_[A-Z0-9_]+_OVERFLOW_CHECKS$/.test(name) && value !== "true"))
            refuse("changes how the code runs, beyond how it is generated");
        else if (name === "CARGO_BUILD_TARGET" && /\.json$|^\[/.test(value.trim()))
            refuse("builds for a target spec file or several targets");
        else if (/^CARGO_UNSTABLE_/.test(name))
            refuse("turns on an unstable cargo option");
        else if (name === "CARGO_ALIAS_VERUS")
            refuse("makes `cargo verus` run something else");
        else if (/^(?:LD_PRELOAD|LD_AUDIT|LD_LIBRARY_PATH|DYLD_.+|COMPILER_PATH|GCC_EXEC_PREFIX|LIBRARY_PATH|CPATH|C_INCLUDE_PATH|CPLUS_INCLUDE_PATH|(?:CC|CXX|LD|AR|CFLAGS|CXXFLAGS|LDFLAGS)(?:_.+)?|(?:MOLD|LLVM|CLANG)_.+)$/.test(name))
            refuse("hands a C compiler, the linker or the loader other code, programs, flags or search paths");
    }
    clean[pathName] = kept.join(delimiter);
    if (windows)
        clean.PATHEXT = cleanPathExtensions;
    if (bundled !== undefined)
        clean.VERUS_Z3_PATH = bundled;
    return { env: clean, untrusted, trusted, problems, lines, refused };
}
function accountRust(tools, release) {
    try {
        const version = JSON.parse(readFileSync(join(release, "version.json"), "utf8"));
        const target = /^(\d+\.\d+\.\d+)-[a-zA-Z0-9_-]+/.exec(version.verus.toolchain);
        if (!target)
            return undefined;
        const dir = join(realPath(tools), "rust", target[1]);
        const rust = archivedRust(dir, target[0]);
        if (!rust || realPathAsStored(rust.bin) !== rust.bin || realPathAsStored(rust.env.RUSTUP_HOME) !== rust.env.RUSTUP_HOME)
            return undefined;
        const toolchainBin = realPathAsStored(join(rust.env.RUSTUP_HOME, "toolchains", target[0], "bin"));
        if (under(toolchainBin, [rust.env.RUSTUP_HOME]))
            return { ...rust, toolchainBin };
    }
    catch {
        return undefined;
    }
}
/**
 * The name Verus gives its release bundle for a platform, as Node names the platform: the processor (`x86` for x64),
 * then the system (`macos` for darwin, `win` for win32), as in the release's `verus-<version>-arm64-macos.zip`, which
 * unpacks to `verus-arm64-macos`. A platform Verus ships no bundle for gets a name the same way, which no release has.
 */
const verusBundleName = (platform = process.platform, arch = process.arch) => `${arch === "x64" ? "x86" : arch}-${platform === "darwin" ? "macos" : platform === "win32" ? "win" : platform}`;
/**
 * The platforms `release` has a bundle for that pdd-kit knows the name of (see verusBundleName): Node's
 * `<platform>-<arch>`. A digest under another name, such as a musl Linux's, installs nothing until pdd-kit knows what
 * Verus names that bundle: it is never given the name of another platform's.
 */
const verusPlatforms = (release) => Object.keys(release.sha256).filter(platform => /^[a-z0-9]+-[a-z0-9]+$/.test(platform));
/**
 * The shell script that installs `release`'s Verus bundle for the machine it runs on, which it reads from `uname` and,
 * on Linux, its C library (see system.ts), so the same script serves a CI runner and a person's machine, whichever
 * wrote it; or, given `platform` (as Node names it, such as `win32-arm64`), that platform's bundle, as the account names
 * the one it looks for: a Node that runs emulated, x64 on an ARM64 machine, looks for another bundle than `uname` names.
 * It is one command a line, so `.join("; ")` is the same script on one line. A machine `release` has no bundle for, such
 * as a Linux whose C library is musl, stops it before anything is downloaded, naming the platforms it has bundles for.
 * Nothing of the bundle lands where a program runs from before it is checked: it downloads the zip into a folder mktemp
 * makes, outside every folder the account trusts; stops unless the zip's SHA-256 is the one `release` pins
 * for that bundle; unpacks it there; and only then moves that `.verus` into pdd-kit's tools folder,
 * `${PDD_KIT_TOOLS_HOME:-$HOME/.pdd-kit/tools}/verus/<version>`, where the account finds and trusts it. The folder is PDD
 * Kit's when this script makes it (one `mkdir`, which fails when it is there) or when its mark is, byte for byte, the one
 * line an install writes for this version (the same test `pdd-kit uninstall --purge` and pdd-kit's own installs apply).
 * Then the script last leaves that mark, `.pdd-kit-tool.json` naming the tool, its version and a random id of this
 * install, by which `pdd-kit uninstall --purge` knows the folder is PDD Kit's to remove. A repair takes the old mark away
 * before it touches the bundle, so an uninstall that listed the folder while the repair ran keeps what the repair put
 * there. A folder that was there before without the mark stays unmarked, and so does one whose id couldn't be read from
 * /dev/urandom. Every program it runs is the system's own (system.ts's `system_run`, and Windows' own curl under Git for Windows),
 * never one PATH names. VERUS_RELEASES_URL names a mirror in GitHub's layout, which the checksum holds to as well.
 */
function verusInstallLines(release, only) {
    const platforms = verusPlatforms(release);
    const rows = only === undefined ? patternsOf(platforms) : [[only, "*"]];
    const bundles = rows.flatMap(([platform, patterns]) => {
        const [system, arch] = platform.split("-");
        return platforms.includes(platform) ? [`${patterns}) bundle=${verusBundleName(system, arch)} pinned=${release.sha256[platform]} ;;`] : [];
    });
    // The id of the mark an install leaves, `{"tool":"verus","version":"<version>","id":"<id>"}`, as sed reads it from that
    // one line; the mark is PDD Kit's only when that record under that id is the whole file, byte for byte.
    const markId = `s/^{"tool":"verus","version":"${release.version.replace(/[.[\]*^$\\/]/g, "\\$&")}","id":"\\([0-9a-f-]\\{1,\\}\\)"}$/\\1/p`;
    return [
        "set -eu",
        systemProgramLine,
        `version=${release.version}`,
        systemLine,
        `case "$system" in ${bundles.join(" ")} *) echo "Verus $version has no build for ${only ?? "this machine ($system)"}, so nothing was installed: pdd-kit installs it on ${platformsText(platforms)}" >&2; exit 1 ;; esac`,
        'work="$(system_run mktemp -d)"',
        "trap 'system_run rm -rf \"$work\"' EXIT",
        'zip="$work/verus.zip"',
        // Git for Windows' own folders hold no curl: Windows' is the system's own there.
        `case "$system" in MINGW* | MSYS*) curl="$(system_run cygpath -u -S)/curl.exe" ;; *) curl="$(system_program curl)" || { echo "there is no curl in the system's folders, so nothing was installed" >&2; exit 1; } ;; esac`,
        `"$curl" --proto '=https,file' --tlsv1.2 -sSfL -o "$zip" "\${VERUS_RELEASES_URL:-https://github.com/verus-lang/verus/releases/download}/release/$version/verus-$version-$bundle.zip"`,
        'sum="$(system_run sha256sum "$zip" 2>/dev/null || system_run shasum -a 256 "$zip")"',
        `[ "\${sum%% *}" = "$pinned" ] || { echo "verus-$version-$bundle.zip has SHA-256 \${sum%% *}, not the $pinned pdd-kit pins, so nothing was installed" >&2; exit 1; }`,
        ...findUnzipLines(),
        unzipLine('"$zip"', '"$work/.verus"'),
        'dest="${PDD_KIT_TOOLS_HOME:-$HOME/.pdd-kit/tools}/verus/$version"',
        'mark="$dest/.pdd-kit-tool.json"',
        'system_run mkdir -p "${dest%/*}"',
        `if system_run mkdir "$dest" 2>/dev/null; then own=yes; elif [ -f "$mark" ] && [ ! -L "$mark" ] && old="$(system_run sed -n '${markId}' "$mark")" && [ -n "$old" ] && printf '{"tool":"verus","version":"%s","id":"%s"}\\n' "$version" "$old" | system_run cmp -s - "$mark"; then own=yes; system_run rm -f "$mark"; else own=no; fi`,
        'system_run rm -rf "$dest/.verus"',
        'system_run mv "$work/.verus" "$dest/.verus"',
        `if [ "$own" = yes ] && id="$(system_run od -An -N16 -tx1 /dev/urandom | system_run tr -d ' \\n')" && [ -n "$id" ]; then printf '{"tool":"verus","version":"%s","id":"%s"}\\n' "$version" "$id" > "$mark"; fi`,
    ];
}
/** The folder of pdd-kit's tools folder that holds `version`'s bundle for a platform, as a shell word. */
const verusToolsBundle = (version, platform = process.platform, arch = process.arch) => `\${PDD_KIT_TOOLS_HOME:-$HOME/.pdd-kit/tools}/verus/${version}/.verus/verus-${verusBundleName(platform, arch)}`;
/**
 * Why the account can't run Verus `version`, with the fix, when the PATH it runs every command with (`environment`'s, of
 * trusted folders only) has no verus: the verus the caller's PATH has, where it really is and why the account doesn't
 * trust it, or none at all; then, after taking a refused one off PATH, the command that installs the release in pdd-kit's
 * tools folder, where the account finds it itself. Undefined when that PATH has a verus.
 */
function missingVerus(environment, release, platform = process.platform) {
    if (accountVerus(environment, platform) !== undefined)
        return undefined;
    const refused = environment.refused[0];
    const why = refused === undefined ? "there is no verus on PATH"
        : refused.reason.startsWith("whose ") ? `the verus on PATH, ${printedPath(refused.found)}, would run ${refused.reason.slice("whose ".length).replace(/ beside it, /, " from beside it, ")}, where the account never runs a program`
            : `the verus on PATH, ${printedPath(refused.found)}, is ${refused.reason}, where the account never runs a program`;
    // The account finds the release in pdd-kit's tools folder itself: PATH needs nothing, but a Verus it refuses has to leave it.
    const leave = refused === undefined ? "" : `Take ${printedPath(dirname(refused.file))} off PATH, and i`;
    // A platform the release has no bundle for, such as a Linux whose C library is musl, has nothing to install.
    const here = hostPlatform(platform);
    if (!verusPlatforms(release).includes(here))
        return { why, fix: `Verus ${release.version} has no build for this platform, ${here}, so pdd-kit can't install it here: pdd-kit installs it on ${platformsText(verusPlatforms(release))}. Check this crate on one of those platforms.` };
    return { why, fix: `${leave || "I"}nstall Verus ${release.version} in pdd-kit's tools folder, outside the checkout, with the command below, which checks the release's SHA-256 before it unpacks anything; the account finds it there itself. Then run this again:\n  pdd-kit tool verus install` };
}
/** The verus the account runs: the first on the PATH of `environment`, as Rust's Command finds it. */
function accountVerus(environment, platform = process.platform) {
    const path = Object.entries(environment.env).find(([name]) => name.toUpperCase() === "PATH")?.[1] ?? "";
    return onPath("verus", { PATH: path, PATHEXT: cleanPathExtensions }, platform);
}
/**
 * The one way the account runs a command, for the crate at `crate`: `spawner`, with the environment buildEnvironment
 * makes of the caller's, `env`, as each command's whole environment, beside what a command adds. Every command the
 * account runs, cargo, rustc, Verus and the build alike, goes through the `run` it returns, and nothing in this module
 * spawns a process otherwise: the caller's environment is untrusted.
 */
function accountRunner(crate, spawner, verusVersion, env = process.env) {
    const environment = buildEnvironment(crate, verusVersion, env);
    return { run: (argv, options) => spawner(argv, { ...options, clean: true, env: { ...environment.env, ...options.env } }), environment };
}
/** Whether `file` is one of `folders` or inside one. */
const under = (file, folders) => folders.some(folder => file === folder || file.startsWith(`${folder}${sep}`));
/**
 * The folders the trust boundary trusts programs from (see the top of this module), each where it really is, with its
 * links followed: the system's own; cargo's and rustup's homes, at their defaults and where the caller names them
 * (CARGO_HOME's `bin`, RUSTUP_HOME); the Verus releases PDD Kit installs (`verus` in PDD_KIT_TOOLS_HOME, or its
 * default); and the folder of the Node.js running the account, which is as trusted as the account itself. A layered
 * home, such as a machine image's, links each toolchain and release to the image's read-only copy (`<image>/rustup/toolchains/<toolchain>`,
 * `<image>/pdd-kit-tools/verus/<version>`): where that link really leads is trusted, and so are the image's `bin`, where
 * its rustup proxies are, and its rustup's own. Never where a link or a wrapper sits: buildEnvironment trusts none of
 * these inside the project or the temporary folder.
 */
function trustedFolders(env, platform = process.platform) {
    const home = env.HOME || env.USERPROFILE || homedir();
    const system = platform === "win32"
        ? [env.SystemRoot ?? env.SYSTEMROOT, env.ProgramFiles, env["ProgramFiles(x86)"]]
        : ["/usr", "/bin", "/sbin", "/opt", "/nix/store", "/home/linuxbrew/.linuxbrew", "/Library/Developer", "/Applications"];
    const homes = (named, fallback) => [...new Set([named, join(home, fallback)].filter((folder) => !!folder))];
    // What each entry of `folder` that is a link really is, when it is `<root>/<kind>/<name>` outside the home: the
    // copy a layered home links to, and the `bin` folders of its image, `<root>/bin` and `<root>/../bin`.
    const linked = (folder, kind) => {
        try {
            return readdirSync(folder).flatMap(name => {
                const entry = join(folder, name);
                if (!lstatSync(entry).isSymbolicLink())
                    return [];
                const real = realPath(entry);
                if (basename(dirname(real)) !== kind || under(real, [realPath(dirname(folder))]))
                    return [];
                const root = dirname(dirname(real));
                return [real, join(root, "bin"), join(dirname(root), "bin")];
            });
        }
        catch {
            return [];
        }
    };
    const rustup = homes(env.RUSTUP_HOME, ".rustup").flatMap(folder => [folder, ...linked(join(folder, "toolchains"), "toolchains")]);
    const cargo = homes(env.CARGO_HOME, ".cargo").map(folder => join(folder, "bin"));
    const verus = homes(env.PDD_KIT_TOOLS_HOME, join(".pdd-kit", "tools")).flatMap(folder => [join(folder, "verus"), ...linked(join(folder, "verus"), "verus")]);
    return [...new Set([...system, ...rustup, ...cargo, ...verus, dirname(realPath(process.execPath))].filter((folder) => !!folder && existsSync(folder)).map(realPath))];
}
/** The linkers `flags` name: `-C linker=<name>`, and the `ld.<name>` a C compiler runs for `-fuse-ld=<name>`. */
function linkersIn(flags) {
    const named = [];
    for (let at = 0; at < flags.length; at++) {
        // `-C linker=x`, `-Clinker=x`, `-C=linker=x` and `--codegen linker=x` alike, as rustc reads them (see rustflagProblems).
        const codegen = /^(?:-C|--codegen)(=?)(.*)$/s.exec(flags[at]);
        const option = codegen === null ? "" : codegen[1] === "" && codegen[2] === "" ? flags[++at] ?? "" : codegen[2];
        const linker = /^linker=(.*)$/s.exec(option)?.[1];
        if (linker !== undefined)
            named.push(linker);
        for (const match of option.matchAll(/-fuse-ld=([a-z]+)/g))
            named.push(`ld.${match[1]}`);
    }
    return named;
}
/** The PATHEXT every command the account runs on Windows gets (see buildEnvironment). */
const cleanPathExtensions = ".COM;.EXE;.BAT;.CMD";
/**
 * Each extension a program that starts another by its bare name on Windows may add: `.exe` (Rust's Command), `.com`
 * (Node's child_process), `.ps1` (PowerShell), the PATHEXT the account's commands get, and each of the caller's own,
 * which its shells use: lower case, as Windows compares names.
 */
const windowsExtensions = (env) => [...new Set([".exe", ".com", ".ps1", ...cleanPathExtensions.split(";"), ...(Object.entries(env).find(([key]) => key.toUpperCase() === "PATHEXT")?.[1] ?? "").split(";")]
        .filter(extension => /^\.[^.\\/:]+$/.test(extension)).map(extension => extension.toLowerCase()))];
/**
 * The programs in `folder` a process may start by a bare name, each with that name: elsewhere each file by its own; on
 * Windows each file with an extension any starter may add (windowsExtensions), by its name without it.
 */
function programsIn(folder, env, platform) {
    let names;
    try {
        names = readdirSync(folder);
    }
    catch {
        return [];
    }
    if (platform !== "win32")
        return names.map(name => ({ name, program: name }));
    const extensions = windowsExtensions(env);
    return names.flatMap(name => extensions.filter(extension => name.toLowerCase().endsWith(extension) && name.length > extension.length).map(extension => ({ name, program: name.slice(0, -extension.length) })));
}
/**
 * Where `name`, a program run by name, is on the PATH of `env`, as Rust's Command finds it (cargo, rustc and Verus start
 * the programs this looks for), with its links followed, or undefined when it isn't: the first executable file of that
 * name, as the filesystem finds it; on Windows the first `<name>.exe`, or `name` itself when it has an extension, its case
 * ignored.
 */
function onPath(name, env, platform = process.platform) {
    const path = Object.entries(env).find(([key]) => key.toUpperCase() === "PATH")?.[1] ?? "";
    const wanted = platform !== "win32" || windowsExtensions(env).some(extension => name.toLowerCase().endsWith(extension)) ? name : `${name}.exe`;
    for (const dir of path.split(delimiter)) {
        const folder = dir || ".";
        let found;
        if (platform === "win32") {
            try {
                const match = readdirSync(folder).find(entry => entry.toLowerCase() === wanted.toLowerCase());
                if (match !== undefined)
                    found = join(folder, match);
            }
            catch {
                continue;
            }
        }
        else
            found = join(folder, wanted);
        if (found === undefined || !existsSync(found) || !statSync(found).isFile())
            continue;
        if (platform !== "win32") {
            try {
                accessSync(found, constants.X_OK);
            }
            catch {
                continue;
            }
        }
        return realPath(found);
    }
    return undefined;
}
/**
 * The cargo configuration of the crate at `crate` (`cargo config get`, from its folder up and CARGO_HOME, read with the
 * account's `run`), read for what can make Verus check, or the build ship, other code than cargo metadata shows: any
 * `[env]` variable, which cargo hands every program it runs, rustc and the linker among them; a compiler wrapper or
 * another rustc; a source replacement; `paths` overrides; a `[patch]`; an `[unstable]` option; a build script's output
 * overridden; an `alias` for `verus`; rustflags beyond lints and code generation (see rustflagProblems); a profile key
 * that changes how the code runs; a target spec file; an alternative registry's index a file of the project sets; and a
 * linker, set there or in the caller's environment `env` (with `-C linker` or `-fuse-ld`, too), that isn't a standard
 * one named bare, or that the caller's PATH finds in a folder of the project or the temporary folder
 * (`environment.untrusted`), or outside the system's and the Rust toolchain's folders, or doesn't find at all for a
 * target this build links for; and the toolchain rustup's proxies run, the crate's own build's and Verus's, outside the
 * trusted folders. As lines to print (a runner, which changes nothing that is built, is a note) and problems that fail
 * the account, each naming the key and the file it came from, or the variable, and a linker's problem the program PATH
 * finds and what to do. The keys are read as paths, a key with a dot in it (`cfg(target_feature =
 * "sse4.2")`) one segment.
 */
async function buildConfigProblems(crate, run, environment, env = process.env) {
    const lines = [];
    const problems = [];
    const inside = (file) => under(file, environment.untrusted);
    const ask = async (format) => run(["cargo", "config", "get", "-Zunstable-options", ...format], { cwd: crate, timeoutMs: quickTimeoutMs, env: { RUSTC_BOOTSTRAP: "1" } });
    const [json, shown] = [await ask(["--format", "json"]), await ask(["--show-origin"])];
    if (json.exit_code !== 0)
        return { lines, problems: [`UNREAD build configuration: \`cargo config get\` failed in ${printedPath(crate)}, so whether it hands rustc other code or flags than cargo metadata shows is unknown: ${printedTail(lastChars(json.stderr.trim(), 400))}`] };
    // Where each key was set: the file `--show-origin` names on its line; for an array, which cargo merges from every file
    // that sets it, the file of each element.
    const origins = new Map();
    const elements = new Map();
    for (const entry of configEntries(shown.stdout)) {
        const key = JSON.stringify(configKey(entry));
        const origin = /#\s*([^#\n]+)$/m.exec(entry)?.[1]?.trim();
        if (origin !== undefined)
            origins.set(key, origin);
        elements.set(key, [...entry.matchAll(/^\s+".*",?\s*#\s*([^#\n]+)$/gm)].map(match => match[1].trim()));
    }
    let parsed;
    try {
        parsed = JSON.parse(json.stdout);
    }
    catch {
        return { lines, problems: [`UNREAD build configuration: \`cargo config get\` in ${printedPath(crate)} printed no configuration, so whether it hands rustc other code or flags than cargo metadata shows is unknown: ${printedTail(lastChars(json.stdout.trim(), 200))}`] };
    }
    const keys = [];
    const flatten = (value, path) => {
        if (value !== null && typeof value === "object" && !Array.isArray(value))
            for (const [key, inner] of Object.entries(value))
                flatten(inner, [...path, key]);
        else
            keys.push([path, value]);
    };
    flatten(parsed, []);
    const originOf = (path) => origins.get(JSON.stringify(path)) ?? origins.get(JSON.stringify([...path, "value"]));
    const from = (path) => `${path.join(".")} (${printedPath(originOf(path) ?? "cargo's configuration")})`;
    const variables = new Set();
    const strings = (value) => Array.isArray(value) ? value.map(String) : String(value).split(/\s+/).filter(Boolean);
    // The linkers the build that ships here runs by name, each with where it was set and, when it was set for one target,
    // that target's triple.
    const linkers = [];
    const tripleOf = (path) => path[0] === "target" && !path[1].startsWith("cfg(") ? path[1] : undefined;
    for (const [path, value] of keys) {
        const refuse = (why) => problems.push(`BUILD CONFIG ${from(path)} = ${JSON.stringify(value)}: ${why}, so what Verus checked may not be what rustc builds or what ships`);
        const [head, second] = path;
        if (head === "env") {
            // A variable set as a table, `{ value, force, relative }`, is one key.
            if (variables.has(second))
                continue;
            variables.add(second);
            problems.push(`BUILD CONFIG ${from(["env", second])}: sets ${second} for every program cargo runs, rustc, a C compiler and the linker among them, so what Verus checked may not be what rustc builds or what ships`);
        }
        else if (head === "build" && ["rustc", "rustc-wrapper", "rustc-workspace-wrapper"].includes(second))
            refuse("cargo runs it in place of rustc or around it");
        else if (head === "build" && second === "target" && (Array.isArray(value) || /\.json$/.test(String(value))))
            refuse("builds for a target spec file or several targets");
        else if (head === "source" && path.at(-1) === "replace-with")
            refuse("replaces a source of crates with another, and cargo metadata still names the first");
        else if (head === "registries" && path.length === 3 && path[2] === "index" && second !== "crates-io" && originOf(path) !== undefined && inside(realPath(originOf(path))))
            refuse("names another index for a registry from a file of the project, which can hand an unlocked build other bytes");
        else if (head === "paths")
            refuse("overrides dependencies with local folders");
        else if (head === "patch" || head === "replace")
            refuse("puts other crates in place of the ones the manifests name");
        else if (head === "unstable")
            refuse("turns on an unstable cargo option");
        else if (head === "alias" && second === "verus")
            refuse("makes `cargo verus` run something else");
        else if ((head === "build" || head === "host" || head === "target" || head === "profile") && path.at(-1) === "rustflags") {
            const flags = strings(value);
            problems.push(...rustflagProblems(flags, index => `${path.join(".")} (${printedPath(elements.get(JSON.stringify(path))?.[index] ?? originOf(path) ?? "cargo's configuration")})`));
            for (const name of linkersIn(flags))
                linkers.push({ name, where: `CONFIG ${from(path)}`, triple: tripleOf(path) });
        }
        else if (head === "profile" && path.length >= 3) {
            const key = path.at(-1);
            if (!(profileKeys.has(key) || (key === "overflow-checks" && value === true)))
                refuse("changes how the code runs, beyond how it is generated");
        }
        else if ((head === "target" || head === "host") && path.at(-1) === "linker" && path.length <= 3) {
            if (!plainLinker(String(value)))
                refuse("links with a program other than a standard linker");
            else
                linkers.push({ name: String(value), where: `CONFIG ${from(path)}`, triple: tripleOf(path) });
        }
        else if (head === "target" && path.at(-1) === "runner" && path.length === 3)
            lines.push(`note: ${from(path)} runs the built binaries; it changes nothing that is built`);
        else if (head === "target" && path.length > 3)
            refuse("overrides what a package's build script tells rustc");
    }
    for (const [name, value] of Object.entries(env)) {
        if (value === undefined || value === "")
            continue;
        const triple = /^CARGO_TARGET_(.+)_LINKER$/.exec(name)?.[1];
        if (triple !== undefined || name === "CARGO_HOST_LINKER")
            linkers.push({ name: value, where: `ENV ${name}`, ...triple === undefined ? {} : { triple } });
        else if (name === "CARGO_ENCODED_RUSTFLAGS")
            for (const linker of linkersIn(value.split("\x1f")))
                linkers.push({ name: linker, where: `ENV ${name}` });
        else if (name === "RUSTFLAGS" || name === "CARGO_BUILD_RUSTFLAGS" || /^CARGO_(?:TARGET|PROFILE|HOST)_.*RUSTFLAGS$/.test(name))
            for (const linker of linkersIn(value.split(/\s+/).filter(Boolean)))
                linkers.push({ name: linker, where: `ENV ${name}` });
    }
    // The targets this build links for: the host's, which rustc names, and the one cargo is told to build for. A linker set
    // for another target never runs here; one set for every target, or by a cfg(…) key, may.
    const snake = (triple) => triple.toUpperCase().replace(/[-.]/g, "_");
    const triples = new Set();
    if (linkers.length) {
        const host = /^host: (\S+)$/m.exec((await run(["rustc", "-vV"], { cwd: crate, timeoutMs: quickTimeoutMs })).stdout)?.[1];
        const build = parsed.build?.target;
        for (const triple of [host, typeof build === "string" ? build : env.CARGO_BUILD_TARGET])
            if (triple)
                triples.add(snake(triple));
    }
    // A linker named bare is whatever the caller's PATH finds first, which the build that ships here runs: the trust
    // boundary trusts it only from the trusted folders (see trustedFolders), and one PATH doesn't find, for a target this
    // build links for, is a program nobody knows.
    const { trusted } = environment;
    for (const { name, where, triple } of linkers) {
        // Any other is refused as it is (see plainLinker, plainLinkArg).
        if (!plainLinker(name) && !/^ld\.(?:lld|mold|gold|bfd)$/.test(name))
            continue;
        const fix = `install ${name} under ${trusted.map(printedPath).join(", ")}, or ${where.startsWith("ENV") ? "unset the variable" : "remove the key"}`;
        const found = onPath(name, env);
        if (found === undefined) {
            if (triple === undefined || triples.size === 0 || triples.has(snake(triple)))
                problems.push(`BUILD ${where}: the linker ${name} isn't on PATH, so which program links what ships here isn't known: ${fix}`);
        }
        else if (inside(found))
            problems.push(`BUILD ${where}: the linker ${name} is ${printedPath(found)}, a program of the project or the temporary folder, so what ships may not be what Verus checked: ${fix}`);
        else if (!under(found, trusted))
            problems.push(`BUILD ${where}: the linker ${name} is ${printedPath(found)}, outside the folders the system, the Rust toolchain and PDD Kit install programs in, so what ships may not be what Verus checked: ${fix}`);
    }
    // The toolchains rustup's proxies run, with their links followed: the crate's own build's (the caller's
    // RUSTUP_TOOLCHAIN when it names one, else the crate's rust-toolchain.toml or the default) and Verus's.
    const verus = await verusToolchain(run, crate);
    for (const [whose, toolchain] of [["the crate's own build", env.RUSTUP_TOOLCHAIN || undefined], ...("toolchain" in verus ? [["Verus", verus.toolchain]] : [])]) {
        const printed = await run(["rustc", "--print", "sysroot"], { cwd: crate, timeoutMs: quickTimeoutMs, ...toolchain === undefined ? {} : { env: { RUSTUP_TOOLCHAIN: toolchain } } });
        const sysroot = printed.stdout.trim();
        // A toolchain that doesn't run fails what it is asked for elsewhere.
        if (printed.exit_code !== 0 || !isAbsolute(sysroot))
            continue;
        const found = realPath(sysroot);
        if (inside(found) || !under(found, trusted))
            problems.push(`BUILD ENV rustc: ${whose} compiles with the toolchain at ${printedPath(found)}, ${inside(found) ? "in a folder of the project or the temporary folder" : "outside the folders the system, the Rust toolchain and PDD Kit install programs in"}, so the build that ships here may not be what Verus checked: install it under ${trusted.map(printedPath).join(", ")}`);
    }
    return { lines, problems };
}
/** The key an entry of `cargo config get --show-origin` sets, as its segments without the quotes TOML writes around them: `target`, `cfg(unix)`, `runner` for `target.'cfg(unix)'.runner = …`. */
function configKey(entry) {
    const segments = [];
    let at = 0;
    while (at < entry.length && entry[at] !== "=" && entry[at] !== " ") {
        const quote = entry[at] === "'" || entry[at] === '"' ? entry[at] : undefined;
        const end = quote === undefined ? entry.slice(at).search(/[.= ]/) : entry.indexOf(quote, at + 1);
        const stop = end === -1 ? entry.length : quote === undefined ? at + end : end;
        segments.push(entry.slice(quote === undefined ? at : at + 1, stop));
        at = quote === undefined ? stop : stop + 1;
        if (entry[at] === ".")
            at++;
    }
    return segments;
}
/** The entries of `cargo config get --show-origin`: each starts at a line that begins in column 0 with its key and runs over the indented lines of its array or table. */
function configEntries(text) {
    const entries = [];
    for (const line of text.split("\n")) {
        if (line === "" || line.startsWith("#"))
            continue;
        if (/^[A-Za-z_]/.test(line))
            entries.push(line);
        else if (entries.length)
            entries[entries.length - 1] += `\n${line}`;
    }
    return entries;
}
/**
 * The trusted items of one target's log (`items`) that are methods of an impl that target's build compiles and the
 * account trusts as the compiler's (`compilers`, each with its type, its trait and the place rustc's record gives the
 * derive that wrote it), so that, compared with a trust list, they need no line. Each must be a method of an impl Verus
 * ignores whose entry in rustc's impl names for that log (`implNames`, every trait impl the log holds, checked or not)
 * names a credited impl's type and trait, each by the full path rustc and Verus resolved, at that derive's own place;
 * and no other impl among those names may be of that trait for that type. An impl written for the type through an
 * alias, or of another trait with the same last name, is never one of these, nor is an item of a test build's log,
 * which no target's build compiles.
 */
function compilersItemsOf(items, implNames, compilers, crate, root) {
    if (implNames === undefined || !compilers.length)
        return [];
    const selfOf = (self) => withoutGenerics(self).replace(/\s+/g, "");
    // Every impl the log holds, by type and trait.
    const implsOf = new Map();
    for (const name of implNames.values()) {
        const key = `${selfOf(name.self)}\0${name.trait}`;
        implsOf.set(key, (implsOf.get(key) ?? 0) + 1);
    }
    const credited = new Set(compilers.map(entry => `${entry.self}\0${entry.trait}\0${entry.path}\0${entry.line}`));
    return items.filter(item => {
        if (item.id !== "external" || item.trait === undefined || item.ignored)
            return false;
        const name = implNames.get(parentPath(item.path));
        if (name === undefined)
            return false;
        const key = `${selfOf(name.self)}\0${name.trait}`;
        const path = resolveFile(name.file, crate, root);
        return implsOf.get(key) === 1 && name.trait === friendlyName(item.trait) && path !== undefined && credited.has(`${key}\0${path}\0${name.line}`);
    });
}
/** The crate types Cargo links into a package's other targets (its `is_linkable`), so their runs build the library too. */
const linkedKinds = ["lib", "rlib", "dylib", "proc-macro"];
/**
 * Whether the run of the target `flags` name, in `entry`, shows each crate it builds verified whole. `cargo verus` gives
 * `--output-json` to every crate of the target's package the run builds, and each writes its own document: the
 * target's and, for any target but the library, the library's when the target links it (a cdylib or staticlib alone it
 * doesn't). A document names no crate and the crates may finish in either order, so there must be exactly one for each
 * crate, each of the entire crate, a success with no error, from a run that exits 0 with its log read: then the
 * target's is one of them. A run whose standard output the runner cut short holds none.
 */
function verifiedWhole(account, flags, entry) {
    const documents = account.documents ?? [];
    const linked = flags[0] !== "--lib" && (entry.targets ?? []).some(target => target.kind.some(kind => linkedKinds.includes(kind)));
    return account.exit === 0 && account.items !== undefined && documents.length === (linked ? 2 : 1) && documents.every(each => each.entire && each.success && each.errors === 0 && !each.virError);
}
/**
 * The obligation of one target the account runs Verus on, a library or binary, or a test build when its sources hold a
 * SPOT or a refuted test, its source: `verified`, which only a run that shows each crate it builds verified whole (see
 * verifiedWhole) is evidence of, whatever a crate of another package prints.
 */
function targetObligation(ledger, target) {
    ledger.source(target);
    return ledger.obligation(target, "verified", target, target);
}
/**
 * Verus's own account of what it trusts in each library and binary target of the crate at `opened`, read from its VIR log
 * (from a renamed copy when its logger panics on a non-ASCII identifier), with every check that keeps that account whole:
 * the crate expanded as the build and as the verifier compiles it must hold the same items (expand.ts), a build script
 * must not look for the verifier, a spec of outside code must sit in the spec module, which may define no macro, the
 * proof-oriented tests must verify and each refuted one must be rejected, and some target must hold code Verus
 * verifies. The impls Verus's log can't show (an impl of a trait rustc uses on its own, an unsafe impl, a Drop impl, an
 * impl of a known trait for a type Verus doesn't know that verified code still reaches) are read from what the build
 * compiles. Then, with `expectFile`, the account is compared
 * with a trust list, as the earlier layout keeps one beside its crate; without, each assumption must carry its
 * `// TRUSTED: <why>` comment (justify.ts), and `files` limits that to the files one plan owns. `matches` is true only
 * when every log was read and every check passed. Every command runs through accountRunner, with `spawner`.
 */
async function trustAccount(opened, expectFile, spawner, release, files) {
    // The account runs with targets of its own to place once (see placements).
    if (placements.getStore() === undefined)
        return await placements.run(new Map(), () => trustAccount(opened, expectFile, spawner, release, files));
    const verusVersion = release.version;
    // The crate as cargo and rustc name it, with its links followed, so a place either reports is one of the sources read here.
    const crate = realPath(opened);
    const { run, environment } = accountRunner(crate, spawner, verusVersion);
    // Without a verus it trusts, the account reads no log: say where the verus is, or that there is none, and the install.
    // Without a trust list, the account's last line is its ledger's verdict: justified only on Verus's own evidence for
    // every target it runs, with nothing refused, unread or incomplete.
    const ledger = new TrustLedger();
    /** The account of a crate whose VIR logs weren't read at all, for the reason `line` gives. */
    const unread = (line) => ({ lines: [ledger.incomplete(line), ...ledger.verdict(expectFile).lines], matches: false });
    const noVerus = missingVerus(environment, release);
    if (noVerus !== undefined)
        return unread(`VERUS: ${noVerus.why}, so no VIR log was read. ${noVerus.fix}`);
    // Cargo's metadata of the build graph, read once: the workspace's packages, and the folders every copy of it holds.
    const found = await cargoMetadata(crate, run, true);
    if (found.error !== undefined)
        return { lines: [found.error], matches: false };
    // The folder the account builds and cleans in must be one it may use, before anything builds there.
    const placement = accountTargetProblem(crate, found.metadata);
    if (placement !== undefined)
        return unread(placement);
    const members = new Set(found.metadata.workspace_members ?? found.metadata.packages.map(entry => entry.id));
    const workspace = found.metadata.packages.filter(entry => entry.id === undefined || members.has(entry.id));
    const here = workspace.filter(entry => entry.manifest_path === undefined || resolve(dirname(entry.manifest_path)) === resolve(crate));
    // A crate scaffold hasn't set up: Verus would check nothing in it, so say how to set it up instead of checking it.
    if (here.length && !here.some(verifies))
        return unread(`NOT SET UP ${printedPath(crate)}: package ${here.map(entry => entry.name).join(", ")} doesn't set verify = true under [package.metadata.verus], so Verus would check nothing in it. Run pdd-kit tool verus scaffold --crate ${printedPath(shQuote(crate))}, which sets it up, then run this again.`);
    const lines = [];
    const packages = here.length ? here : workspace.filter(entry => {
        if (verifies(entry))
            return true;
        lines.push(`note: package ${entry.name} doesn't set verify = true under [package.metadata.verus], so Verus checks nothing in it and its account isn't read`);
        return false;
    });
    const note = await toolchainNote(resolve(crate), run);
    if (note !== undefined)
        lines.push(note);
    const root = projectRootOf(crate);
    const all = [];
    // The items of each target's own log that are methods of an impl that target's build compiles and the account trusts
    // as the compiler's (see compilersImpl): compared with a trust list, they need no line.
    const compilersItems = new Set();
    const sources = [];
    const config = await buildConfigProblems(crate, run, environment);
    lines.push(...environment.lines, ...config.lines);
    const problems = [...environment.problems, ...config.problems];
    const buildScripts = [];
    const glue = [];
    let verifiedTargets = 0;
    /** Targets whose Verus run failed (1 to 125) with no verification result counting an error, as when rustc refuses the code, and targets whose verification failed. */
    let refusedTargets = 0;
    let failedTargets = 0;
    const resolved = { sites: [], missing: [], drops: new Set() };
    let complete = true;
    for (const entry of packages) {
        const dir = entry.manifest_path === undefined ? resolve(crate) : dirname(entry.manifest_path);
        const own = [];
        const packageSources = await Promise.all((await rustSources(dir)).sort().map(readSource));
        const buildOnly = listedBuildOnlyAttributes(packageSources);
        const buildOnlyCode = listedBuildOnlyModules(packageSources);
        // The library first: a binary's log also holds the items of the library it uses, which aren't the binary's own.
        const libraryItems = new Set();
        const isLibrary = (target) => target.kind.some(kind => kind !== "bin" && builtKinds.includes(kind));
        for (const target of [...entry.targets ?? []].sort((a, b) => Number(isLibrary(b)) - Number(isLibrary(a)))) {
            const flags = target.kind.some(kind => kind !== "bin" && builtKinds.includes(kind)) ? ["--lib"] : target.kind.includes("bin") ? ["--bin", target.name] : undefined;
            if (target.kind.includes("custom-build") && target.src_path !== undefined) {
                buildScripts.push(resolve(target.src_path));
                const problem = await buildScriptProblem(target.src_path);
                if (problem !== undefined)
                    problems.push(problem);
            }
            if (flags === undefined)
                continue;
            const label = `${entry.name} ${flags.join(" ")}`;
            const unknownTarget = targetObligation(ledger, label);
            if (unknownTarget !== undefined)
                lines.push(unknownTarget);
            const first = await targetAccount(crate, entry.name, crateNameOf(target.name), flags, run, verusVersion, accountTarget(crate, found.metadata), [], projectRootOf(crate), found.metadata);
            // Only the run kept goes into the ledger: one set aside for a renamed copy's records nothing.
            const account = settled(ledger, first.unreadable === undefined ? first : await renamedAccount(crate, entry.name, crateNameOf(target.name), flags, run, verusVersion, found.metadata, first.printerStops) ?? first);
            lines.push(...account.lines);
            problems.push(...account.problems ?? []);
            // The crate must verify: a log Verus wrote before it failed is no account of verified code, and Verus writes none
            // for a crate it refuses before its solver runs.
            if ((account.errors ?? 0) === 0 && account.exit !== null && account.exit > 0 && account.exit < 126)
                refusedTargets++;
            if ((account.errors ?? 0) > 0)
                failedTargets++;
            // Verus's own account of the target is in the documents its run writes (see verifiedWhole); results of part of any
            // crate say nothing of the rest.
            if ((account.documents ?? []).some(each => !each.entire))
                problems.push(`PARTIAL    ${label}: Verus verified only part of a crate (a --verify-* flag), so its results say nothing of the rest`);
            if (verifiedWhole(account, flags, entry))
                ledger.evidence("verified", label, `Verus's run of ${label}`);
            if (account.exit !== 0 || (account.errors ?? 0) > 0)
                problems.push(`NOT VERIFIED ${entry.name} ${flags.join(" ")}: cargo verus verify exits ${account.exit ?? "with no code"}${account.errors === undefined ? "" : ` with ${account.errors} verification error(s)`}${account.items === undefined ? "" : ", so its log accounts for code Verus didn't verify"}: ${printedTail(lastChars(account.output.trim(), 600))}`);
            if (account.items === undefined)
                complete = false;
            else
                own.push(...account.items);
            if (flags[0] === "--lib")
                for (const item of account.verified ?? [])
                    libraryItems.add(item);
            // A binary whose own crate Verus's log, read whole, shows nothing of (no function, no type, beside its library's)
            // holds no code any proof is about: it is unverified glue, trusted as a whole, and its expansions aren't compared. A
            // library never is: other crates' proofs may rest on it. Each linking attribute in what it builds still needs a
            // TRUSTED attribute of its own in the sources, since it can change what verified code does at link or run time.
            if (flags[0] === "--bin" && account.items !== undefined && account.verified !== undefined && [...account.verified].every(item => libraryItems.has(item))) {
                glue.push(`unverified glue  ${entry.name} ${flags.join(" ")}  the crate ${crateNameOf(target.name)} holds no code Verus verifies (no function or type of its own in Verus's log), so what it compiles is trusted as a whole, and its build isn't compared with what the verifier compiles`);
                const shipped = await plainExpansion(crate, entry.name, flags, run, found.metadata);
                if (shipped.exit_code === 0 && !expansionPrinted(shipped.stdout))
                    problems.push(`UNEXPANDED ${entry.name} ${flags.join(" ")}: the plain build printed no expansion, so its linking attributes can't be counted`);
                else if (shipped.exit_code !== 0)
                    problems.push(`UNEXPANDED ${entry.name} ${flags.join(" ")}: the crate as it ships doesn't expand, so it doesn't build: ${printedTail(lastChars(shipped.stderr.trim(), 600))}`);
                else {
                    // Each linking attribute it builds is matched with its own TRUSTED site, never a total: a TRUSTED attribute on
                    // an item the build leaves out, or in another target's files, must not stand for another one.
                    if (target.src_path === undefined)
                        problems.push(`UNREAD ${entry.name} ${flags.join(" ")}: cargo metadata names no root file for the binary, so which of the sources it builds, and so which TRUSTED attribute stands for each linking attribute it holds, can't be told`);
                    else
                        for (const reason of unmatchedLinking(shipped.stdout, packageSources, [resolve(target.src_path)]))
                            problems.push(`LINKING ATTRIBUTES IN GLUE ${entry.name} ${flags.join(" ")}: what it builds holds ${reason}`);
                }
                continue;
            }
            // Every trait impl the build compiles is read from its expansion, and each that is trust is placed where it is
            // written, one TRUSTED line per impl. Trust: an impl Verus doesn't verify (by its log, never by where it sits) of a
            // trait Verus knows or rustc uses on its own (a lang item's or an auto trait), and every unsafe impl. An impl
            // rustc's built-in derive writes token for token, from a derive rustc's own record shows is that built-in, is
            // trusted as part of the compiler and needs none; one marked `#[automatically_derived]` that rustc's built-in
            // derive doesn't write is forged.
            const compiled = await compiledImpls(crate, entry.name, crateNameOf(target.name), flags, target.edition ?? "2021", run, found.metadata, packageSources, dir);
            const rustcUses = await langTraits(run, crate);
            if (!("error" in compiled))
                problems.push(...compiled.problems);
            if ("error" in compiled)
                problems.push(`UNEXPANDED ${entry.name} ${flags.join(" ")}: so which impls the build compiles is unknown: ${compiled.error}`);
            else if ("error" in rustcUses)
                problems.push(`UNREAD ${entry.name} ${flags.join(" ")}: so which traits rustc uses on its own is unknown: ${rustcUses.error}`);
            else if (account.vir === undefined)
                problems.push(`UNREAD ${entry.name} ${flags.join(" ")}: Verus's log wasn't read, so which impls it verified is unknown`);
            else {
                const vir = account.vir;
                const where = (source, line) => `${printedPath(relative(dir, source.path).split(sep).join("/"))}:${line}`;
                // Verified: the compiler's own record says Verus checked it. Each impl path in the log whose every method starts
                // inside this impl's exact span (and in no impl written inside it) belongs to it alone; the impl is verified
                // when as many paths belong to it as the expansion has copies of it (one per call of the macro_rules! it is
                // written in), and each copy takes one of its own: of the copy's trait, for its Self type, with a function of
                // any mode, and with as many that run as the copy has. Where it sits, or a line number, never decides.
                const verifiedImpls = new Set();
                const indexes = new Map();
                const spans = compiled.impls.flatMap(impl => impl.site === undefined ? [] : [impl.site]);
                const paths = new Map();
                for (const method of vir.methods) {
                    const path = resolveFile(method.file, dir, root);
                    const source = path === undefined ? undefined : packageSources.find(candidate => candidate.path === path);
                    let owner;
                    if (source !== undefined) {
                        if (!indexes.has(source))
                            indexes.set(source, lineIndex(source.text));
                        const offset = indexes.get(source).offsetOf(method.line, method.column);
                        let innermost;
                        for (const span of spans)
                            if (span.source === source && span.at <= offset && offset < span.stop && (innermost === undefined || span.at > innermost.at))
                                innermost = { index: span.index, at: span.at };
                        owner = innermost?.index;
                    }
                    const entry = paths.get(method.impl) ?? { methods: [], owner, mixed: false };
                    if (entry.methods.length && entry.owner !== owner)
                        entry.mixed = true;
                    entry.methods.push(method);
                    paths.set(method.impl, entry);
                }
                const bySite = new Map();
                for (const impl of compiled.impls)
                    if (impl.site !== undefined)
                        bySite.set(impl.site.index, [...bySite.get(impl.site.index) ?? [], impl]);
                for (const [index, copies] of bySite) {
                    const owned = [...paths.values()].filter(entry => !entry.mixed && entry.owner === index);
                    if (owned.length !== copies.length)
                        continue;
                    const taken = new Set();
                    const matched = copies.filter(copy => {
                        const fit = owned.find(entry => !taken.has(entry)
                            && copy.traits.includes(lastRustSegment(friendlyName(entry.methods[0].trait)))
                            && (entry.methods[0].self === undefined || !/^[A-Za-z_][A-Za-z0-9_:]*$/.test(copy.shown) || friendlyName(entry.methods[0].self) === copy.self)
                            && entry.methods.filter(method => method.exec).length === copy.methods);
                        if (fit !== undefined)
                            taken.add(fit);
                        return fit !== undefined;
                    });
                    if (matched.length === copies.length)
                        for (const copy of copies)
                            verifiedImpls.add(copy);
                }
                const verified = (impl) => verifiedImpls.has(impl);
                const tagsOf = (trait) => {
                    const path = trait.includes("<") ? trait.slice(0, trait.indexOf("<")) : trait;
                    const name = path.split("::").at(-1);
                    return [...new Set([trait, `${name}${trait.slice(path.length)}`, name])];
                };
                const drops = (account.items ?? []).filter(item => item.id === "drop" && !item.ignored);
                for (const drop of drops) {
                    resolved.drops.add(drop.path);
                    const impl = compiled.impls.find(found => found.traits.includes(rustName("Drop")) && found.self === friendlyName(drop.path));
                    if (impl === undefined)
                        resolved.missing.push(`MISSING    drop ${friendlyName(drop.path)}  (rustc finds a Drop impl for it that Verus ignores, and none the build compiles is for it by its full path, so it can't be placed: write it as impl Drop for the type's own name in its own module)`);
                }
                const generated = [];
                const credited = [];
                for (const impl of compiled.impls) {
                    const lang = impl.traits.find(trait => rustcUses.has(trait));
                    const known = impl.traits.find(trait => vir.traits.has(trait));
                    if (!impl.unsafe && lang === undefined && known === undefined)
                        continue;
                    const at = impl.site ?? impl.region;
                    const place = at === undefined ? "" : `  ${where(at.source, at.line)}`;
                    // Trusted as part of the compiler: what rustc's built-in derive writes, token for token, and by rustc's own record
                    // of the build, written by the derive on the type that is that built-in. An impl of a trait rustc's derive
                    // writes whose derive isn't that built-in (another macro of that name, or a macro's `derive`) is `notBuiltin`,
                    // whatever its tokens, and the account names the macro that ran.
                    const builtin = impl.derived && impl.reference !== undefined ? impl.builtin ?? { refused: "rustc's record of the build wasn't read" } : undefined;
                    if (impl.reference === true && builtin !== undefined && "derive" in builtin) {
                        credited.push({ self: impl.self, trait: withoutGenerics(impl.trait).replace(/\s+/g, "").replace(/^::/, ""), path: builtin.source.path, line: builtin.line });
                        generated.push(`compiler-trusted  impl ${impl.trait} for ${impl.shown}${place}  (${builtin.derive} at ${where(builtin.source, builtin.line)} is rustc's built-in ${builtin.macro}, by rustc's own record of the build, and the impl is what it writes, token for token)`);
                        continue;
                    }
                    const notBuiltin = builtin !== undefined && "refused" in builtin ? builtin.refused : undefined;
                    // Forged where a derive's mark can't be a derive's: on an impl whose text a source writes (rustc's derive writes
                    // none there, as a `#[$a]` in a macro_rules! body would hide from a reading of the source), or, when it isn't
                    // the compiler's, on a type whose own definition Verus reads: there Verus reads the mark as a derive's and
                    // takes the impl in or leaves it out by its trait. On any other type, one an external_type_specification gives a
                    // spec among them, Verus treats the impl as it treats any other, so it is a macro's impl like the rest
                    // (typed-builder's, for a UI framework's component; thiserror's Display).
                    if (impl.derived && (impl.site !== undefined || vir.types.has(impl.self))) {
                        problems.push(`FORGED #[automatically_derived] impl ${impl.trait} for ${impl.shown}${place}: ${impl.site !== undefined ? "a source writes this impl's text (a macro_rules! body's `#[$attribute]` among them), and only rustc's derive may mark an impl so" : notBuiltin !== undefined ? `${impl.reference === true ? "its tokens are what rustc's built-in derive writes, but" : "rustc's built-in derive on the type's definition doesn't write it, token for token, and"} the derive that writes it isn't that built-in (${notBuiltin}), and only rustc's built-in derive may mark an impl so on a type Verus reads` : "rustc's own derive on the type's definition doesn't write it, token for token, so a macro wrote it and marked it as a derive's"}`);
                        continue;
                    }
                    if (!impl.unsafe && verified(impl))
                        continue;
                    const what = impl.unsafe ? `unsafe impl ${impl.trait} for ${impl.shown}, an axiom whatever its trait` : `trait impl ${impl.trait} for ${impl.shown}, ${lang !== undefined ? "a trait rustc uses on its own" : "a trait Verus knows"}, which Verus doesn't verify${notBuiltin === undefined ? "" : `, written by a derive that isn't rustc's built-in (${notBuiltin})`}`;
                    if (at === undefined) {
                        resolved.missing.push(`MISSING    ${what}  (a ${impl.derived ? "derive" : "macro"} wrote it, and nothing places it where a TRUSTED comment can sit: write the impl by hand, with its comment)`);
                        continue;
                    }
                    resolved.sites.push({ label: what, source: at.source, line: at.line, item: `impl ${impl.trait} for ${impl.shown}${impl.site === undefined ? "" : ` #${impl.site.index}`}`, tags: tagsOf(impl.trait) });
                }
                if (generated.length)
                    lines.push(`--- ${generated.length} impl(s) rustc's built-in derives write, trusted as part of the compiler, so they need no TRUSTED comment`, ...generated);
                for (const item of compilersItemsOf(account.items ?? [], account.implNames, credited, dir, root))
                    compilersItems.add(item);
                // Every impl Verus's log lists as one it doesn't check of a trait it knows is among those read here: the build
                // compiles at least as many impls of that trait that Verus doesn't verify.
                const listed = new Map();
                for (const item of account.items ?? []) {
                    if (item.ignored || item.trait === undefined || item.id !== "external")
                        continue;
                    const trait = lastRustSegment(friendlyName(item.trait));
                    if (!listed.has(trait))
                        listed.set(trait, new Set());
                    listed.get(trait).add(parentPath(item.path));
                }
                for (const [trait, owners] of listed) {
                    const read = compiled.impls.filter(impl => impl.traits.includes(trait) && !verified(impl)).length;
                    if (read < owners.size)
                        resolved.missing.push(`MISSING    ${owners.size} impl(s) of ${trait} that Verus lists and doesn't check, and the build's expansion shows ${read} it doesn't verify, so some can't be placed`);
                }
            }
            // A target counts as verified only when Verus's log holds a function or a type of its own: a library whose every
            // item sits outside verus! has nothing an account could be about.
            if ([...account.verified ?? []].some(item => flags[0] === "--lib" || !libraryItems.has(item)))
                verifiedTargets++;
            const besideLibrary = flags[0] === "--bin" && (entry.targets ?? []).some(other => other.kind.some(kind => kind !== "bin" && builtKinds.includes(kind)));
            const expansion = await compareExpansions(crate, entry.name, flags, run, found.metadata, buildOnly, account.ghost === undefined ? undefined : { crate: crateNameOf(target.name), ghost: account.ghost, traits: account.ghostTraits ?? new Set(), ...target.edition === undefined ? {} : { edition: target.edition }, ...target.src_path === undefined ? {} : { root: resolve(target.src_path) } }, besideLibrary, buildOnlyCode);
            lines.push(...expansion.lines);
            problems.push(...expansion.problems);
        }
        all.push(...own);
        sources.push(...packageSources);
        const rootTarget = (entry.targets ?? []).find(target => target.kind.includes("lib")) ?? (entry.targets ?? []).find(target => target.kind.includes("bin"));
        const specDir = rootTarget?.src_path === undefined ? join(dir, "src") : dirname(rootTarget.src_path);
        const specFiles = packageSources.map(source => source.path).filter(path => path === join(specDir, `${specModuleName}.rs`) || path.startsWith(`${join(specDir, specModuleName)}${sep}`));
        if (specFiles.length) {
            for (const item of own) {
                if (!outsideSpecs.has(item.id))
                    continue;
                const path = resolveFile(item.file, dir, root);
                if (path === undefined || !specFiles.includes(path))
                    problems.push(`OUTSIDE THE SPEC MODULE ${item.id} ${friendlyName(item.path)}  ${printedPath(item.file)}:${item.line}  (a spec of code outside verus! goes in ${printedPath(relative(dir, join(specDir, `${specModuleName}.rs`)).split(sep).join("/"))}, the one place for it: Verus refuses a second spec of one type, and two plans writing one each pass alone and break the crate together)`);
            }
            for (const source of packageSources.filter(source => specFiles.includes(source.path))) {
                if (/\bmacro_rules\s*!|#\s*\[\s*macro_export\b/.test(source.code))
                    problems.push(`MACRO IN THE SPEC MODULE ${printedPath(relative(dir, source.path).split(sep).join("/"))}: a macro defined there writes its specs wherever it is called, out of the one place for them`);
            }
            // A trait's spec with no method leaves no item in Verus's log, so its place is read from the source.
            for (const source of packageSources.filter(source => !specFiles.includes(source.path))) {
                for (const match of source.code.matchAll(/#\s*\[\s*verifier\s*(?:::|\()\s*external_trait_specification\b/g))
                    problems.push(`OUTSIDE THE SPEC MODULE external_trait_specification  ${printedPath(relative(dir, source.path).split(sep).join("/"))}:${source.code.slice(0, match.index).split("\n").length}  (a spec of code outside verus! goes in ${printedPath(relative(dir, join(specDir, `${specModuleName}.rs`)).split(sep).join("/"))}, the one place for it)`);
            }
        }
        // Each file by its path from the crate, with `/` between names on every system, as the account shows it.
        const show = (path) => pathFrom(crate, path);
        const tests = await proofTests(ledger, dir, entry, packageSources, run, verusVersion, found.metadata, show);
        lines.push(...tests.lines);
        // Without a trust list, each SPOT the package's sources mark is an obligation, and a test target's verified run that
        // holds it its evidence.
        if (expectFile === undefined) {
            const spots = spotObligations(ledger, packageSources, show);
            lines.push(...spots.lines);
            for (const fn of tests.verified) {
                const key = spotKey(show(fn.file), fn.line, fn.column, fn.name);
                if (spots.keys.has(key))
                    ledger.evidence("spot", key, `a test target's run of ${entry.name}`);
            }
        }
        problems.push(...tests.problems);
        if (!tests.complete)
            complete = false;
        // What the tests' logs add: the items of test code, and of anything else only test builds compile.
        // A test build's item of a path a production item has is left out as that item, but not as one of the compiler's:
        // that build's impl at the path is another compilation's, so it keeps its own line.
        const seen = new Set(all.filter(item => !compilersItems.has(item)).map(item => `${item.id} ${item.path}`));
        for (const item of tests.items)
            if (!seen.has(`${item.id} ${item.path}`)) {
                seen.add(`${item.id} ${item.path}`);
                all.push(item);
            }
    }
    if (!lines.length)
        return { lines: [`${printedPath(crate)} builds no library or binary crate.`], matches: false };
    // An account with nothing verified holds no assumption only because there is nothing to check: it fails, never passes.
    if (verifiedTargets === 0 && complete)
        problems.push(`NOTHING VERIFIED ${printedPath(crate)}: no target of it holds a function or a type of its own that Verus verifies, so its account has nothing to hold`);
    const declared = all.filter(item => outsideSpecs.has(item.id));
    if (declared.length)
        lines.push("--- outside specs the crate declares (a plan reuses these and never declares one again)", ...declared.map(item => `declared   ${item.id} ${friendlyName(item.path)}`));
    if (glue.length)
        lines.push(`--- ${glue.length} target(s) of unverified glue, trusted as a whole`, ...glue);
    if (problems.length)
        lines.push(`--- ${problems.length} place(s) that make the account fail whatever its comments or list say`, ...problems.map(problem => ledger.refusal(problem)));
    const ignored = all.filter(item => item.ignored);
    if (ignored.length)
        lines.push(`--- ${ignored.length} item(s) Verus ignores, which verified code can't call without a contract and so need no TRUSTED comment`);
    const refusal = refusedTargets > 0 && failedTargets === 0 ? { refused: true } : {};
    if (expectFile !== undefined) {
        const expected = await readFile(resolve(expectFile), "utf8").catch(() => undefined);
        if (expected === undefined)
            lines.push(ledger.incomplete(`--- ${printedPath(expectFile)} can't be read, so nothing was compared`));
        else if (!complete)
            lines.push(ledger.incomplete(`--- a VIR log above couldn't be read, so the trust account is incomplete`));
        else {
            // Each difference from the list is a refusal: the account matches the list only where the ledger holds, every
            // target's run verified whole too.
            const compared = compareTrust(all.filter(item => !compilersItems.has(item)), expected, expectFile);
            lines.push(compared.header, ...compared.differences.map(difference => ledger.refusal(difference)));
        }
        const verdict = ledger.verdict(expectFile);
        lines.push(...verdict.lines);
        return { lines, matches: verdict.justified, ...verdict.justified ? {} : refusal };
    }
    // A file Verus places an item in, under the project but outside the crate's folder (a #[path] module), is read too.
    const known = new Set(sources.map(source => source.path));
    for (const item of all) {
        if (item.ignored || item.trait !== undefined)
            continue;
        const path = resolveFile(item.file, resolve(crate), root);
        if (path === undefined || known.has(path))
            continue;
        known.add(path);
        const source = await readSource(path).catch(() => undefined);
        if (source !== undefined)
            sources.push(source);
    }
    // A listed file or folder that holds no source read here would leave nothing to hold to its comments: a typo, or a
    // file a plan names that moved, fails, as justify decides what a file owns.
    const read = sources.map(source => source.path);
    const unlisted = (files ?? []).filter(file => {
        const path = [...absoluteFiles(crate, [file])][0];
        return !read.some(source => source === path || (path.endsWith(sep) && source.startsWith(path)));
    });
    const listed = read.filter(path => path.startsWith(`${resolve(crate)}${sep}`)).map(path => relative(crate, path).split(sep).join("/")).sort();
    for (const file of unlisted)
        lines.push(ledger.refusal(`FILES      ${printedPath(file)} names no source the account read, so no TRUSTED comment was checked for it. The crate's sources: ${listed.slice(0, 20).map(printedPath).join(", ")}${listed.length > 20 ? `, and ${listed.length - 20} more` : ""}`));
    const justified = justify(all, sources, resolve(crate), root, files === undefined ? undefined : absoluteFiles(crate, files), buildScripts, resolved, complete);
    // Each assumption with no TRUSTED comment of its own, and each TRUSTED comment that sits on nothing, is refused.
    const refused = new Set(justified.refused);
    lines.push(`--- every assumption and where its reason is written${files === undefined ? "" : `, for the files ${files.map(printedPath).join(", ")}`}`, ...justified.lines.map((line, index) => refused.has(index) ? ledger.refusal(line) : line));
    if (!complete)
        lines.push(ledger.incomplete("INCOMPLETE a VIR log above couldn't be read, so what Verus verified and takes on trust there is unknown"));
    const verdict = ledger.verdict();
    lines.push(...verdict.lines);
    return { lines, matches: verdict.justified, ...verdict.justified ? {} : refusal };
}
/** Runs a command the way the committed script does, with Node's own `spawn`. */
const spawnCommand = (argv, options) => new Promise(done => {
    const env = options.clean ? { ...options.env } : { ...process.env, ...options.env };
    // On Windows Node looks for a program named by its bare name in the folder it runs in before PATH, and so does what that
    // program starts by name unless NoDefaultCurrentDirectoryInExePath is set: there the program is found here, in the
    // command's own PATH folders that name their drive or share (never an empty or relative entry, which names the folder
    // the runner is in), and the variable is set.
    const windows = process.platform === "win32";
    const pathName = Object.keys(env).filter(name => name.toUpperCase() === "PATH").sort()[0];
    const folders = (pathName === undefined ? "" : env[pathName] ?? "").split(";").filter(folder => /^([A-Za-z]:[\\/]|[\\/]{2}[^\\/]+[\\/][^\\/]+)/.test(folder));
    // The extensions as onPath reads them from the whole environment: PATHEXT by whichever spelling comes first.
    const extensions = Object.keys(env).find(name => name.toUpperCase() === "PATHEXT");
    const program = !windows || /[\\/:]/.test(argv[0]) ? argv[0] : folders.length ? onPath(argv[0], { PATH: folders.join(";"), PATHEXT: extensions === undefined ? undefined : env[extensions] }, "win32") : undefined;
    if (program === undefined) {
        const missing = `${argv[0]} isn't on the command's PATH, so it wasn't started`;
        return done({ exit_code: null, stdout: "", stderr: missing, timed_out: false, error: missing });
    }
    if (windows) {
        for (const name of Object.keys(env))
            if (name.toUpperCase() === "NODEFAULTCURRENTDIRECTORYINEXEPATH")
                delete env[name];
        env.NoDefaultCurrentDirectoryInExePath = "1";
    }
    const child = spawn(program, argv.slice(1), { cwd: options.cwd, env, stdio: ["ignore", "pipe", "pipe"] });
    const stdout = [];
    const stderr = [];
    let timedOut = false;
    let exited;
    let grace;
    let settled = false;
    const ended = { stdout: false, stderr: false };
    const timer = options.timeoutMs === undefined ? undefined : setTimeout(() => {
        timedOut = true;
        // Once the command has exited, what holds its output is a process it started, which killing it wouldn't end.
        if (exited === undefined)
            child.kill("SIGKILL");
        else
            finish(exited.code);
    }, options.timeoutMs);
    child.stdout.on("data", (chunk) => stdout.push(chunk));
    child.stderr.on("data", (chunk) => stderr.push(chunk));
    child.stdout.on("end", () => { ended.stdout = true; });
    child.stderr.on("end", () => { ended.stderr = true; });
    // Output a process the command started still held open when reading stopped is cut short.
    const finish = (code, error) => {
        if (settled)
            return;
        settled = true;
        clearTimeout(timer);
        clearTimeout(grace);
        child.stdout.destroy();
        child.stderr.destroy();
        const cut = error === undefined && exited !== undefined;
        done({
            exit_code: code, stdout: Buffer.concat(stdout).toString("utf8"), stderr: `${Buffer.concat(stderr).toString("utf8")}${error ? error.message : ""}`, timed_out: timedOut,
            ...cut && !ended.stdout ? { stdout_truncated: true } : {}, ...cut && !ended.stderr ? { stderr_truncated: true } : {},
            ...error === undefined ? {} : { error: error.message },
        });
    };
    child.on("error", error => finish(null, error));
    // Once the command has exited, its output is read for a short grace only.
    child.on("exit", code => {
        exited = { code };
        grace = setTimeout(() => finish(code), outputGraceMs);
    });
    child.on("close", code => finish(code));
});
/** How the committed gate is called for Verus. */
const verusGateCall = "node .github/pdd-kit/trust-gate.mjs verus [--crate <dir>] [--files <file,...>] [--expect <trusted.txt>]";
const verusGateUsage = `usage: ${verusGateCall}`;
/** Why a --files with no file in it is refused: it would limit the check to nothing. */
const noFiles = "--files names no file: list the files the check is limited to, separated by commas";
/** Why --files and --expect together are refused: a trust list is compared with the whole crate's account, so --files would limit nothing. */
const filesWithExpect = "--files and --expect can't be given together: --expect compares the whole crate's account with the trust list, so --files would limit nothing";
/**
 * The options of `node trust-gate.mjs verus`: `--crate <dir>`, `--files <file,...>` (the files one plan owns, relative to the
 * crate) and `--expect <file>` (a trust list, as the earlier layout keeps one), each as two words or as `--name=value`.
 * `--help` or `-h` by itself asks for the usage, and anywhere else is a mistake. Anything else, a missing or empty value,
 * or an option given twice is a mistake to stop on.
 */
function verusGateOptions(args) {
    if (args.length === 1 && (args[0] === "--help" || args[0] === "-h"))
        return { help: true };
    // The gate's 0 means it checked: a help word in a call that checks something is a mistake, never a pass.
    const help = args.find(arg => arg === "--help" || arg === "-h");
    if (help !== undefined)
        return { error: `${help} asks for the usage alone: give it by itself, never in a call that checks something` };
    const values = new Map();
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        const equals = arg.indexOf("=");
        const name = equals === -1 ? arg : arg.slice(0, equals);
        if (name !== "--expect" && name !== "--crate" && name !== "--files")
            return { error: arg.startsWith("-") ? `${name} isn't an option of trust-gate.mjs verus` : `trust-gate.mjs verus takes no argument ${JSON.stringify(arg)}` };
        const value = equals === -1 ? args[++index] : arg.slice(equals + 1);
        if (value === undefined || value === "" || (equals === -1 && value.startsWith("-")))
            return { error: `${name} needs a value` };
        if (values.has(name))
            return { error: `${name} is given twice` };
        values.set(name, value);
    }
    const expect = values.get("--expect");
    const crate = values.get("--crate");
    const files = values.get("--files")?.split(",").map(file => file.trim()).filter(Boolean);
    if (files !== undefined && !files.length)
        return { error: noFiles };
    if (files !== undefined && expect !== undefined)
        return { error: filesWithExpect };
    return { ...expect === undefined ? {} : { expect }, ...crate === undefined ? {} : { crate }, ...files === undefined ? {} : { files } };
}
/**
 * Names the Z3 of the Verus release bundle in `folder` in VERUS_Z3_PATH, for every `cargo verus` this process starts,
 * unless one is named already or the bundle has none. `verus` names it for its driver itself when it is unset, and the
 * driver records the name among the inputs of every crate it builds, so a Cargo that has it unset finds every crate,
 * vstd among them, changed on every run and verifies it again; with it named, a crate nothing changed in stays fresh.
 */
function nameVerusZ3(folder) {
    const z3 = join(folder, process.platform === "win32" ? "z3.exe" : "z3");
    if (!process.env.VERUS_Z3_PATH && existsSync(z3))
        process.env.VERUS_Z3_PATH = z3;
}
/** The release `verus --version`, run with `run`, names, or why there is none. */
async function installedVerus(cwd, run) {
    const result = await run(["verus", "--version"], { cwd, timeoutMs: quickTimeoutMs });
    const version = /^\s*Version:\s*(\S+)/m.exec(result.stdout)?.[1];
    if (result.exit_code === 0 && version !== undefined)
        return { version };
    return { problem: result.exit_code === null && !result.timed_out ? "there is no verus on PATH" : `\`verus --version\` printed no version (exit ${result.exit_code ?? "none"}): ${printedTail(lastChars(`${result.stdout}${result.stderr}`.trim(), 300))}` };
}
/**
/**
 * What `node trust-gate.mjs verus [--crate <dir>] [--files <file,...>] [--expect <trusted.txt>]` does: checks that the
 * Verus the account runs is `release`, the one the script was written for, prints the trust account of the crate
 * (`--crate`, else the current folder) and returns 0 only when it is justified, or matches the list `--expect` names. A
 * mistake in its arguments, or a crate folder that isn't there, returns 2 and runs nothing; a Verus of another release,
 * or none, returns 1. `--help` by itself prints the usage and returns 0, running nothing.
 */
async function checkTrust(args, release) {
    const verusVersion = release.version;
    const options = verusGateOptions(args);
    if ("error" in options) {
        process.stderr.write(`trust-gate.mjs verus: ${options.error}.\n${verusGateUsage}\n`);
        return 2;
    }
    if ("help" in options) {
        process.stdout.write(`${verusGateUsage}\n`);
        return 0;
    }
    const crate = resolve(options.crate ?? process.cwd());
    if (!(await stat(crate).catch(() => undefined))?.isDirectory()) {
        process.stderr.write(`trust-gate.mjs verus: --crate ${printedPath(crate)} isn't a folder.\n${verusGateUsage}\n`);
        return 2;
    }
    const { run, environment } = accountRunner(crate, spawnCommand, verusVersion);
    const noVerus = missingVerus(environment, release);
    if (noVerus !== undefined) {
        process.stderr.write(`trust-gate.mjs verus reads the VIR log of Verus ${verusVersion}, and ${noVerus.why}, so it compared nothing. ${noVerus.fix}\n`);
        return 1;
    }
    const verus = await installedVerus(process.cwd(), run);
    if ("problem" in verus || verus.version !== verusVersion) {
        const program = accountVerus(environment);
        const found = "problem" in verus ? verus.problem : `the Verus on PATH${program === undefined ? "" : `, ${program},`} is ${verus.version}`;
        process.stderr.write(`trust-gate.mjs verus reads the VIR log of Verus ${verusVersion}, and ${found}, so it compared nothing. Install Verus ${verusVersion} in pdd-kit's tools folder, outside the checkout, with the command below, which checks the release's SHA-256 before it unpacks anything, and take the Verus of another release off PATH: the check finds the tools folder's itself when PATH has no verus. Or write trust-gate.mjs again with \`pdd-kit tool verus trust-gate\` from the pdd-kit whose Verus is the one CI installs, and commit it. To install:\n  pdd-kit tool verus install\n`);
        return 1;
    }
    const account = await trustAccount(crate, options.expect, spawnCommand, release, options.files);
    process.stdout.write(`${account.lines.join("\n")}\n`);
    return account.matches ? 0 : 1;
}
return { cargoPackages, accountTarget, accountTargetProblem, accountFolders, accountTargetsHome, accountTargetsMark, systemToolTimeoutMs, boundedRun, windowsToolPath, cutShort, logDrift, specModuleName, specModulePaths, forgetBinary, itemMarkPlaces, langTraits, refutedItems, judgeRefute, refuteTargets, refuteRuns, refuteNameProblem, spotsIn, rustToolchainReady, archivedRust, buildEnvironment, verusBundleName, verusPlatforms, verusInstallLines, verusToolsBundle, missingVerus, accountRunner, onPath, buildConfigProblems, configEntries, trustAccount, spawnCommand, verusGateCall, noFiles, filesWithExpect, verusGateOptions, nameVerusZ3, checkTrust };
})();

const verusGateModule = module_backends_verus_account;
return verusGateModule;
})();

const served = ["verus"];
const usage = "node .github/pdd-kit/trust-gate.mjs verus [--crate <dir>] [--files <file,...>] [--expect <trusted.txt>]";
const [backend, ...rest] = process.argv.slice(2);
if ((backend === "--help" || backend === "-h") && !rest.length) console.log(`usage: ${usage.replaceAll("\n", "\n       ")}`);
else if (backend === "--help" || backend === "-h") {
  console.error(`${backend} asks for the usage alone: give it by itself, or right after the backend, never in a call that checks something.\nusage: ${usage.replaceAll("\n", "\n       ")}`);
  process.exitCode = 2;
}
else if (backend === "verus") process.exitCode = await verusGate.checkTrust(rest, {"version":"0.2026.11.29.f823b28","sha256":{"linux-x64":"1cb9ec46bb68674a46697f1abb50b2471eda7bd91604cc5fca616821678acb16","linux-arm64":"04d4734090552428266cf1b15435f0b604603c4b9ec02dbb1dd1120e62bc3e09","darwin-arm64":"ba1f2414ad310b244e5ce69d92346cce69f63d03a3ebb74e452f5e064335e45d","darwin-x64":"41e7fc6f9b479404c2b62eaaa3ba3ea818e0b5aa7841afb51cafc5419f2d989c","win32-x64":"40e564b0cb5d2407185a1f0a8c5598734ca2c13878284b53b055fe9cc13002e4","win32-arm64":"8d693ef5bcbd53623bf91251f98807dd63fa3f30a5b9e6555f43ddf71877e34e"}});
else if (false) {
} else {
  const add = ["gobra","lemmascript","pulse-c","pulse-csharp","verus"].includes(backend) ? ` Add it with \`pdd-kit tool ${backend} trust-gate\` and commit the file it writes.` : "";
  console.error(`${backend === undefined ? "trust-gate.mjs needs the backend to check first." : `trust-gate.mjs serves ${served.join(", ")}, not ${backend}.${add}`}\nusage: ${usage.replaceAll("\n", "\n       ")}`);
  process.exitCode = 2;
}
