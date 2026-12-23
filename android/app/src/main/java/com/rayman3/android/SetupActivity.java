package com.rayman3.android;

import android.app.Activity;
import android.app.NativeActivity;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.util.TypedValue;
import android.view.Gravity;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

/** Primera pantalla: importa el zip de la copia PC del jugador y luego abre el juego. */
public class SetupActivity extends Activity {
    private static final int REQ_PICK_ZIP = 41;
    private TextView status;
    private Button pick;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        writeToolsDir();
        if (GameData.isReady(this)) {
            startGame();
            return;
        }

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setGravity(Gravity.CENTER);
        int pad = (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, 24, getResources().getDisplayMetrics());
        root.setPadding(pad, pad, pad, pad);

        status = new TextView(this);
        status.setTextSize(16);
        status.setGravity(Gravity.CENTER);
        status.setText("Rayman 3 necesita los datos de tu copia de PC.\n\n"
                + "Elige un .zip que contenga la carpeta Gamedatabin con fix.lvl, tex32_1.cnt, tex32_2.cnt y vignette.cnt.");
        root.addView(status);

        pick = new Button(this);
        pick.setText("Elegir .zip");
        pick.setOnClickListener(v -> openPicker());
        root.addView(pick);

        setContentView(root);
    }

    /** Guarda la carpeta nativa de la app para que el motor encuentre ffmpeg/ffprobe. */
    private void writeToolsDir() {
        try (java.io.FileWriter w = new java.io.FileWriter(new java.io.File(getFilesDir(), "tools_dir.txt"))) {
            w.write(getApplicationInfo().nativeLibraryDir);
        } catch (java.io.IOException e) {
            // Sin ffmpeg las cinemáticas se omiten; el juego sigue funcionando.
        }
    }

    private void openPicker() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("*/*");
        i.putExtra(Intent.EXTRA_MIME_TYPES, new String[] {"application/zip", "application/x-zip-compressed"});
        startActivityForResult(i, REQ_PICK_ZIP);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ_PICK_ZIP || resultCode != RESULT_OK || data == null || data.getData() == null) return;

        Uri uri = data.getData();
        pick.setEnabled(false);
        status.setText("Importando… no cierres la app.");
        new Thread(() -> {
            String error = null;
            try {
                GameData.importZip(this, uri);
            } catch (Exception e) {
                error = e.getMessage() != null ? e.getMessage() : e.toString();
            }
            final String result = error;
            runOnUiThread(() -> {
                if (result == null) {
                    startGame();
                } else {
                    pick.setEnabled(true);
                    status.setText("No se pudo importar: " + result);
                }
            });
        }).start();
    }

    private void startGame() {
        startActivity(new Intent(this, NativeActivity.class));
        finish();
    }
}
