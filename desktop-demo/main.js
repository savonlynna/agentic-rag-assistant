// svlynna Knowledge Assistant — desktop demo (Electron main process)
//
// Demo mode (default): search and extractive answers run offline in the UI.
// Live mode: the user's own Anthropic API key (encrypted with the OS keychain
// via safeStorage) is used here, in the main process, to have Claude write the
// answer from the retrieved excerpts. The renderer never sees the key.

const { app, BrowserWindow, ipcMain, safeStorage, shell } = require("electron");
const path = require("node:path");
const fs = require("node:fs");
const Anthropic = require("@anthropic-ai/sdk");

const MODEL = "claude-haiku-5-5";
const KEY_FILE = () => path.join(app.getPath("userData"), "anthropic-key.bin");

const ANSWER_SCHEMA = {
  type: "object",
  properties: {
    answerable: { type: "boolean" },
    answer: { type: "string" },
  },
  required: ["answerable", "answer"],
  additionalProperties: false,
};

// Same rules as the server's GENERATE_ANSWER_PROMPT.
const system = (company) => `You are the knowledge assistant for ${company}. Answer using ONLY the numbered excerpts you are given from the company's own documents.
Rules:
- Cite every factual sentence with the excerpt number in square brackets, e.g. "Refunds are issued within 5 business days [2]."
- If the excerpts only partly answer the question, answer that part and say clearly what is not covered.
- If they don't answer it at all, set answerable to false and say you couldn't find it in the knowledge base, and suggest who to ask.
- Never invent numbers, dates, names or policy terms.
- Be concise: short paragraphs, or a list with "- " items. Write in the language of the question.`;

function readKey() {
  try {
    return safeStorage.isEncryptionAvailable() ? safeStorage.decryptString(fs.readFileSync(KEY_FILE())) : null;
  } catch {
    return null;
  }
}

function createWindow() {
  const win = new BrowserWindow({
    width: 1360,
    height: 860,
    minWidth: 980,
    minHeight: 640,
    backgroundColor: "#FBFBF8",
    title: "svlynna · Knowledge Assistant (demo)",
    icon: path.join(__dirname, "renderer", "assets", "icon.png"),
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      backgroundThrottling: false,
    },
  });
  win.loadFile(path.join(__dirname, "renderer", "index.html"));
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith("https://")) shell.openExternal(url);
    return { action: "deny" };
  });
  win.webContents.on("will-navigate", (e) => e.preventDefault());

  const shotDir = process.env.SVLYNNA_SCREENSHOTS;
  if (shotDir) win.webContents.once("did-finish-load", () => captureAll(win, shotDir));
}

// SVLYNNA_SCREENSHOTS=<dir>: capture the main screens for README/Upwork, then quit.
async function captureAll(win, dir) {
  fs.mkdirSync(dir, { recursive: true });
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const js = (code) => win.webContents.executeJavaScript(code);
  const shot = async (name) => {
    await wait(500);
    fs.writeFileSync(path.join(dir, name + ".png"), (await win.webContents.capturePage()).toPNG());
  };
  await wait(900);
  await shot("1-welcome");
  await js(`KBUI.ask("How long do refunds take, and can I return a gift?")`);
  await wait(1500);
  await shot("2-cited-answer");
  await js(`document.querySelector('.turn:last-child .cite').click()`);
  await shot("3-source-sheet");
  await js(`document.querySelector('#sheet-close').click(); document.querySelector('.turn:last-child details')?.setAttribute('open','')`);
  await js(`KBUI.ask("Which plans include priority support?")`);
  await wait(1500);
  await js(`document.querySelector('.turn:last-child details')?.setAttribute('open','')`);
  await shot("4-agent-steps");
  await js(`KBUI.ask("What's the weather in Paris tomorrow?")`);
  await wait(1200);
  await shot("5-out-of-scope");
  await js(`document.querySelector('#mode').click()`);
  await shot("6-settings");
  app.quit();
}

ipcMain.handle("key:status", () => ({ hasKey: !!readKey(), canEncrypt: safeStorage.isEncryptionAvailable() }));
ipcMain.handle("key:save", (_e, key) => {
  if (typeof key !== "string" || !key.trim()) throw new Error("Paste an API key first.");
  if (!safeStorage.isEncryptionAvailable()) throw new Error("This computer has no secure key storage, so live mode is unavailable.");
  fs.writeFileSync(KEY_FILE(), safeStorage.encryptString(key.trim()));
  return true;
});
ipcMain.handle("key:clear", () => {
  fs.rmSync(KEY_FILE(), { force: true });
  return true;
});

ipcMain.handle("ai:answer", async (_e, { company, question, excerpts }) => {
  const apiKey = readKey();
  if (!apiKey) throw new Error("No API key saved. Add one in Settings or switch back to demo mode.");
  const client = new Anthropic({ apiKey, timeout: 60_000 });
  const context = excerpts
    .map((x) => `[${x.ref}] ${x.title}${x.section ? " — " + x.section : ""}\n${x.text}`)
    .join("\n\n");
  try {
    const res = await client.messages.create({
      model: MODEL,
      max_tokens: 2048,
      output_config: { format: { type: "json_schema", schema: ANSWER_SCHEMA } },
      system: system(company),
      messages: [{ role: "user", content: `Excerpts:\n${context}\n\nQuestion: ${question}` }],
    });
    if (res.stop_reason === "refusal") throw new Error("Claude declined to answer this question.");
    const block = res.content.find((b) => b.type === "text");
    if (!block) throw new Error("Claude returned no text.");
    return { ...JSON.parse(block.text), usage: res.usage, model: res.model };
  } catch (err) {
    if (err instanceof Anthropic.AuthenticationError) throw new Error("The saved API key was rejected. Check it in Settings.");
    if (err instanceof Anthropic.RateLimitError) throw new Error("Rate limited by the Claude API. Try again in a minute.");
    if (err instanceof Anthropic.APIConnectionError) throw new Error("Could not reach the Claude API. Check your internet connection.");
    if (err instanceof Anthropic.APIError) throw new Error(`Claude API error ${err.status}: ${err.message}`);
    throw err;
  }
});

app.whenReady().then(createWindow);
app.on("window-all-closed", () => app.quit());
