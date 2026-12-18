// 用法：Zotero → 工具 → 开发者 → Run JavaScript，勾选 "Run as async function"，
// 把本文件全部内容粘贴进去，点 Run。
// 作用：按 attach_plan.json 把本文件夹里的 PDF 挂到对应条目下（复制进 Zotero 存储）。
// 已经有 PDF 的条目会跳过，所以重复运行也不会挂重复的附件。
const PLAN = '/home/cw0032/thesis/literature/pdfs_2026/attach_plan.json';
const plan = JSON.parse(await IOUtils.readUTF8(PLAN));
const libID = Zotero.Libraries.userLibraryID;
const rename = Zotero.Attachments.shouldAutoRenameFile(false, libID);
let added = 0, skipped = 0, failed = [];
for (const p of plan) {
  try {
    const item = await Zotero.Items.getByLibraryAndKeyAsync(libID, p.key);
    if (!item) { failed.push(p.key + '：找不到条目'); continue; }
    const atts = Zotero.Items.get(item.getAttachments());
    if (atts.some(a => a.isPDFAttachment())) { skipped++; continue; }
    const opts = { file: p.file, parentItemID: item.id, title: p.title, contentType: 'application/pdf' };
    if (rename) opts.fileBaseName = Zotero.Attachments.getFileBaseNameFromItem(item);
    await Zotero.Attachments.importFromFile(opts);
    added++;
  } catch (e) {
    failed.push(p.key + '：' + e);
  }
}
return `新挂上 ${added} 个 PDF，已有 PDF 跳过 ${skipped} 个，失败 ${failed.length} 个`
  + (failed.length ? '\n' + failed.join('\n') : '');
