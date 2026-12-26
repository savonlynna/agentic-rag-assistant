const { contextBridge, ipcRenderer } = require("electron");

const clean = (p) => p.catch((e) => { throw new Error(String(e.message).replace(/^Error invoking remote method '[^']+': (Error: )?/, "")); });

contextBridge.exposeInMainWorld("svlynnaDesktop", {
  keyStatus: () => ipcRenderer.invoke("key:status"),
  saveKey: (key) => clean(ipcRenderer.invoke("key:save", key)),
  clearKey: () => ipcRenderer.invoke("key:clear"),
  answer: (payload) => clean(ipcRenderer.invoke("ai:answer", payload)),
});
