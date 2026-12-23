export function anonymizeFilename(id: number, filename: string): string {
  const parts = filename.split(".");
  const rawExt = parts.length > 1 ? parts[parts.length - 1].toLowerCase() : "";
  const ext = /^[a-z0-9]{1,5}$/.test(rawExt) ? rawExt : "jpg";
  return `IMG_${String(id).padStart(4, "0")}.${ext}`;
}

export function anonymizeRelativePath(id: number, filename: string): string {
  return `sample_photos/${anonymizeFilename(id, filename)}`;
}
