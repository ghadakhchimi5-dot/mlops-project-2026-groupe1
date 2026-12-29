// CSV reading and writing, without any dependency.

/** Decode a file: UTF-8, or Windows-1252 as saved by older Excel versions. */
export async function readText(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  if (bytes[0] === 0x50 && bytes[1] === 0x4b) {
    throw new Error("C’est un classeur Excel. Enregistrez-le au format CSV, puis importez-le.");
  }
  if (bytes.includes(0)) {
    throw new Error("Ce fichier n’est pas un CSV lisible. Enregistrez-le en CSV UTF-8.");
  }
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return new TextDecoder("windows-1252").decode(bytes);
  }
}

function detectDelimiter(text) {
  const counts = { ",": 0, ";": 0, "\t": 0 };
  let quoted = false;
  for (const char of text) {
    if (char === '"') quoted = !quoted;
    else if (!quoted && (char === "\n" || char === "\r")) break;
    else if (!quoted && char in counts) counts[char] += 1;
  }
  return Object.keys(counts).reduce((best, key) => (counts[key] > counts[best] ? key : best));
}

/** Parse CSV text into [{line, cells}], skipping blank lines. */
export function parseCsv(input) {
  const text = input.replace(/^\uFEFF/, "");
  const delimiter = detectDelimiter(text);
  const rows = [];
  let cells = [];
  let cell = "";
  let quoted = false;
  let line = 1;
  let start = 1;
  const endRow = () => {
    cells.push(cell);
    if (cells.some((value) => value.trim() !== "")) rows.push({ line: start, cells });
    cells = [];
    cell = "";
  };
  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    const newline = char === "\n" || (char === "\r" && text[i + 1] !== "\n");
    if (newline) line += 1;
    if (quoted) {
      if (char !== '"') cell += char;
      else if (text[i + 1] === '"') { cell += '"'; i += 1; } else quoted = false;
    } else if (char === '"' && cell.trim() === "") {
      cell = "";
      quoted = true;
    } else if (char === delimiter) {
      cells.push(cell);
      cell = "";
    } else if (newline) {
      endRow();
      start = line;
    } else if (char !== "\r") {
      cell += char;
    }
  }
  if (quoted) throw new Error(`Un guillemet ouvert à la ligne ${start} n’est jamais refermé.`);
  endRow();
  return rows;
}

/** Quote a cell; text a spreadsheet would run as a formula is neutralised. */
function csvCell(value) {
  let text = String(value ?? "");
  if (/^\s*[=+\-@＝＋－＠]/.test(text) || /^[\t\r\n]/.test(text)) text = `'${text}`;
  return `"${text.replaceAll('"', '""')}"`;
}

/** Semicolons and a BOM, so that a French Excel opens the file correctly. */
export function toCsv(rows) {
  return `\uFEFF${rows.map((row) => row.map(csvCell).join(";")).join("\r\n")}\r\n`;
}
