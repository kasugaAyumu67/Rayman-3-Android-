package com.rayman3.android;

import android.content.Context;
import android.net.Uri;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/** Datos del juego: la copia PC del jugador, importada desde un .zip. */
final class GameData {
    /** Carpeta que lee el motor (R3_DATA apunta aquí). */
    static final String ROOT_DIR = "Rayman3";
    static final String DATA_DIR = "Gamedatabin";
    static final String[] REQUIRED = {"fix.lvl", "tex32_1.cnt", "tex32_2.cnt", "vignette.cnt"};
    private static final String STAGING = "_import";

    private GameData() {}

    static File root(Context c) {
        File external = c.getExternalFilesDir(null);
        return new File(external != null ? external : c.getFilesDir(), ROOT_DIR);
    }

    static boolean isReady(Context c) {
        File data = findChildCI(root(c), DATA_DIR);
        if (data == null) return false;
        for (String name : REQUIRED) {
            if (findChildCI(data, name) == null) return false;
        }
        return true;
    }

    /** Descomprime el zip en una carpeta de paso y deja root/Gamedatabin listo. */
    static void importZip(Context c, Uri uri) throws IOException {
        File root = root(c);
        File staging = new File(root, STAGING);
        deleteRecursive(staging);
        if (!staging.mkdirs()) throw new IOException("no se pudo crear la carpeta de importación");

        try (InputStream raw = c.getContentResolver().openInputStream(uri)) {
            if (raw == null) throw new IOException("no se pudo abrir el zip");
            extract(raw, staging);
        }

        File found = findDataDir(staging, 0);
        if (found == null) throw new IOException("el zip no contiene Gamedatabin/fix.lvl");

        File target = new File(root, DATA_DIR);
        deleteRecursive(target);
        if (!found.renameTo(target)) throw new IOException("no se pudo mover Gamedatabin");
        deleteRecursive(staging);

        if (!isReady(c)) {
            deleteRecursive(target);
            throw new IOException("faltan archivos: " + String.join(", ", REQUIRED));
        }
    }

    private static void extract(InputStream in, File dest) throws IOException {
        String destPath = dest.getCanonicalPath() + File.separator;
        try (ZipInputStream zip = new ZipInputStream(in)) {
            ZipEntry entry;
            byte[] buf = new byte[64 * 1024];
            while ((entry = zip.getNextEntry()) != null) {
                File out = new File(dest, entry.getName());
                // Guardia contra zip-slip: nada puede salir de la carpeta de paso.
                if (!out.getCanonicalPath().startsWith(destPath)) {
                    throw new IOException("entrada insegura en el zip: " + entry.getName());
                }
                if (entry.isDirectory()) {
                    out.mkdirs();
                    continue;
                }
                File parent = out.getParentFile();
                if (parent != null) parent.mkdirs();
                try (OutputStream os = new FileOutputStream(out)) {
                    int n;
                    while ((n = zip.read(buf)) > 0) os.write(buf, 0, n);
                }
                zip.closeEntry();
            }
        }
    }

    /** Busca una carpeta Gamedatabin (sin distinguir mayúsculas) con fix.lvl dentro, hasta 4 niveles. */
    private static File findDataDir(File dir, int depth) {
        if (depth > 4 || dir == null) return null;
        File[] children = dir.listFiles();
        if (children == null) return null;
        for (File child : children) {
            if (child.isDirectory() && child.getName().equalsIgnoreCase(DATA_DIR)
                    && findChildCI(child, "fix.lvl") != null) {
                return child;
            }
        }
        for (File child : children) {
            if (child.isDirectory()) {
                File found = findDataDir(child, depth + 1);
                if (found != null) return found;
            }
        }
        return null;
    }

    /** Hijo directo con ese nombre, sin distinguir mayúsculas (el zip puede venir en otro caso). */
    static File findChildCI(File dir, String name) {
        File[] children = dir.listFiles();
        if (children == null) return null;
        for (File child : children) {
            if (child.getName().equalsIgnoreCase(name)) return child;
        }
        return null;
    }

    private static void deleteRecursive(File f) {
        if (f == null || !f.exists()) return;
        File[] children = f.listFiles();
        if (children != null) for (File child : children) deleteRecursive(child);
        f.delete();
    }
}
