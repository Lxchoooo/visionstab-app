package com.visionstab.app;

import android.Manifest;
import android.app.Activity;
import android.content.ContentUris;
import android.content.ContentValues;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.MediaStore;
import android.provider.OpenableColumns;
import android.util.Log;
import android.view.View;
import android.view.ViewGroup;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.Spinner;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

/**
 * VisionStab (standalone, no root) home screen.
 *
 * Lets the user pick the latest gallery video (or any video via the
 * system picker), choose output resolution / fps / stabilization
 * strength, and runs the two-pass FFmpeg + libvidstab pipeline (see
 * FfmpegStabilizer), writing the result to Movies/VisionStab. The
 * processing runs in a background thread under a foreground service
 * (StabilizeService) so it survives app switching.
 */
public class MainActivity extends Activity {

    private static final String TAG = "VisionStabApp";
    private static final int PERM_REQ = 42;
    private static final int PICK_REQ = 43;
    private static final String OUT_PREFIX = "VID_estabilizado_";

    private TextView latestText;
    private TextView statusText;
    private Button chooseButton;
    private Button copyErrorButton;
    private String lastErrorText = "";
    private Spinner resolutionSpinner;
    private Spinner fpsSpinner;
    private Spinner levelSpinner;
    private Spinner engineSpinner;
    private Button stabilizeButton;
    private ProgressBar progressBar;

    private Uri latestVideoUri;
    private String latestVideoName;
    private Uri selectedVideoUri;
    private String selectedVideoName;
    private static volatile boolean running;
    private Uri pendingOutputUri;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = 64;
        root.setPadding(pad, pad, pad, pad);
        root.setLayoutParams(new ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        TextView title = new TextView(this);
        title.setText("VisionStab");
        title.setTextSize(26);
        root.addView(title);

        TextView modeText = new TextView(this);
        modeText.setText("\nEstabiliza el video que elijas (o el ultimo de la galeria) "
                + "con analisis de dos pasadas (sin root) y lo guarda en "
                + "Movies/VisionStab.\n");
        modeText.setTextSize(15);
        root.addView(modeText);

        latestText = new TextView(this);
        latestText.setTextSize(15);
        root.addView(latestText);

        root.addView(makeLabel("Resolución de salida"));
        resolutionSpinner = makeSpinner(new String[]{"Original", "1080p", "720p", "480p"}, 0);
        root.addView(resolutionSpinner);
        root.addView(makeLabel("FPS de salida"));
        fpsSpinner = makeSpinner(new String[]{"Original", "30", "25", "24"}, 0);
        root.addView(fpsSpinner);
        root.addView(makeLabel("Estabilización"));
        levelSpinner = makeSpinner(new String[]{"Suave", "Equilibrada", "Fuerte"}, 1);
        root.addView(levelSpinner);
        root.addView(makeLabel("Motor"));
        engineSpinner = makeSpinner(new String[]{"Vidstab (FFmpeg)", "Experimental (malla)"}, 0);
        root.addView(engineSpinner);

        chooseButton = new Button(this);
        chooseButton.setText("Elegir video");
        chooseButton.setOnClickListener(v -> pickVideo());
        root.addView(chooseButton);

        stabilizeButton = new Button(this);
        stabilizeButton.setText("Estabilizar video elegido / ultimo");
        stabilizeButton.setOnClickListener(v -> startStabilization());
        root.addView(stabilizeButton);

        progressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progressBar.setMax(100);
        progressBar.setProgress(0);
        root.addView(progressBar);

        statusText = new TextView(this);
        statusText.setTextSize(15);
        root.addView(statusText);

        copyErrorButton = new Button(this);
        copyErrorButton.setText("Copiar error completo");
        copyErrorButton.setVisibility(View.GONE);
        copyErrorButton.setOnClickListener(v -> copyLastError());
        root.addView(copyErrorButton);

        setContentView(root);

        if (!hasVideoPermission()) {
            requestVideoPermission();
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        refreshLatest();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == PERM_REQ) {
            refreshLatest();
        }
    }

    private boolean hasVideoPermission() {
        if (Build.VERSION.SDK_INT >= 33) {
            return checkSelfPermission(Manifest.permission.READ_MEDIA_VIDEO)
                    == PackageManager.PERMISSION_GRANTED;
        }
        return checkSelfPermission(Manifest.permission.READ_EXTERNAL_STORAGE)
                == PackageManager.PERMISSION_GRANTED;
    }

    private void requestVideoPermission() {
        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(new String[]{Manifest.permission.READ_MEDIA_VIDEO}, PERM_REQ);
        } else {
            requestPermissions(new String[]{Manifest.permission.READ_EXTERNAL_STORAGE}, PERM_REQ);
        }
    }

    private TextView makeLabel(String text) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextSize(15);
        tv.setPadding(0, 24, 0, 4);
        return tv;
    }

    private Spinner makeSpinner(String[] items, int selected) {
        Spinner spinner = new Spinner(this);
        ArrayAdapter<String> adapter = new ArrayAdapter<>(this,
                android.R.layout.simple_spinner_item, items);
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        spinner.setAdapter(adapter);
        spinner.setSelection(selected);
        return spinner;
    }

    private void pickVideo() {
        if (running) return;
        Intent intent = new Intent(Intent.ACTION_PICK, MediaStore.Video.Media.EXTERNAL_CONTENT_URI);
        intent.setType("video/*");
        try {
            startActivityForResult(intent, PICK_REQ);
        } catch (Throwable t) {
            statusText.setText("No se pudo abrir el selector de videos: " + t.getMessage());
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == PICK_REQ && resultCode == RESULT_OK
                && data != null && data.getData() != null) {
            selectedVideoUri = data.getData();
            selectedVideoName = queryDisplayName(selectedVideoUri);
            latestText.setText("\nVideo elegido: " + selectedVideoName + "\n");
            stabilizeButton.setEnabled(true);
            statusText.setText("Video elegido. Tocá Estabilizar cuando quieras.");
        }
    }

    private String queryDisplayName(Uri uri) {
        Cursor cursor = null;
        try {
            cursor = getContentResolver().query(uri,
                    new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null);
            if (cursor != null && cursor.moveToFirst()) {
                String name = cursor.getString(0);
                if (name != null && !name.isEmpty()) return name;
            }
        } catch (Throwable t) {
            Log.w(TAG, "display name query failed: " + t);
        } finally {
            if (cursor != null) cursor.close();
        }
        String segment = uri.getLastPathSegment();
        return segment != null ? segment : uri.toString();
    }

    private void refreshLatest() {
        if (running) return;
        if (!hasVideoPermission()) {
            latestVideoUri = null;
            latestVideoName = null;
            if (selectedVideoUri != null) {
                latestText.setText("\nVideo elegido: " + selectedVideoName + "\n");
                stabilizeButton.setEnabled(true);
            } else {
                latestText.setText("\nFalta el permiso de videos para buscar el ultimo clip.\n");
                stabilizeButton.setEnabled(false);
            }
            return;
        }
        latestVideoUri = null;
        latestVideoName = null;
        Cursor cursor = null;
        try {
            // Skip our own stabilized outputs so pressing the button twice
            // does not re-stabilize an already stabilized file.
            cursor = getContentResolver().query(
                    MediaStore.Video.Media.EXTERNAL_CONTENT_URI,
                    new String[]{MediaStore.Video.Media._ID, MediaStore.Video.Media.DISPLAY_NAME},
                    MediaStore.Video.Media.DISPLAY_NAME + " NOT LIKE ?",
                    new String[]{OUT_PREFIX + "%"},
                    MediaStore.Video.Media.DATE_ADDED + " DESC");
            if (cursor != null && cursor.moveToFirst()) {
                long id = cursor.getLong(0);
                latestVideoName = cursor.getString(1);
                latestVideoUri = ContentUris.withAppendedId(
                        MediaStore.Video.Media.EXTERNAL_CONTENT_URI, id);
            }
        } catch (Throwable t) {
            Log.w(TAG, "latest video query failed: " + t);
        } finally {
            if (cursor != null) cursor.close();
        }
        if (selectedVideoUri != null) {
            latestText.setText("\nVideo elegido: " + selectedVideoName + "\n");
            stabilizeButton.setEnabled(true);
        } else if (latestVideoUri != null) {
            latestText.setText("\nUltimo video: " + latestVideoName + "\n");
            stabilizeButton.setEnabled(true);
        } else {
            latestText.setText("\nNo encontre videos en la galeria.\n");
            stabilizeButton.setEnabled(false);
        }
    }

    private Uri createOutputEntry() {
        ContentValues values = new ContentValues();
        String outName = OUT_PREFIX + System.currentTimeMillis() + ".mp4";
        values.put(MediaStore.Video.Media.DISPLAY_NAME, outName);
        values.put(MediaStore.Video.Media.MIME_TYPE, "video/mp4");
        if (Build.VERSION.SDK_INT >= 29) {
            values.put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/VisionStab");
            values.put(MediaStore.Video.Media.IS_PENDING, 1);
        }
        return getContentResolver().insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values);
    }

    private void copyLastError() {
        if (lastErrorText == null || lastErrorText.isEmpty()) return;
        ClipboardManager clipboard = (ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
        if (clipboard == null) return;
        clipboard.setPrimaryClip(ClipData.newPlainText("VisionStab error", lastErrorText));
        Toast.makeText(this, "Error copiado al portapapeles", Toast.LENGTH_SHORT).show();
    }

    private void startStabilization() {
        final Uri inputUri = selectedVideoUri != null ? selectedVideoUri : latestVideoUri;
        final String inputName = selectedVideoUri != null ? selectedVideoName : latestVideoName;
        if (running || inputUri == null) return;
        final Uri outputUri = createOutputEntry();
        if (outputUri == null) {
            statusText.setText("No se pudo crear el archivo de salida.");
            return;
        }
        pendingOutputUri = outputUri;
        running = true;
        stabilizeButton.setEnabled(false);
        copyErrorButton.setVisibility(View.GONE);
        progressBar.setProgress(0);
        statusText.setText("Procesando " + inputName + " ...");
        Log.i(TAG, "start offline stabilization: " + inputName + " -> " + outputUri);

        FfmpegStabilizer.maxHeight = new int[]{0, 1080, 720, 480}[resolutionSpinner.getSelectedItemPosition()];
        FfmpegStabilizer.fpsCap = new double[]{0, 30, 25, 24}[fpsSpinner.getSelectedItemPosition()];
        FfmpegStabilizer.stabLevel = levelSpinner.getSelectedItemPosition();
        try {
            startForegroundService(new Intent(this, StabilizeService.class));
        } catch (Throwable t) {
            Log.w(TAG, "could not start foreground service: " + t);
        }
        new Thread(() -> {
            try {
                if (engineSpinner.getSelectedItemPosition() == 1) {
                    GridStabilizer.stabilize(MainActivity.this, inputUri, outputUri,
                            (stage, percent) -> runOnUiThread(() -> {
                                progressBar.setProgress(percent);
                                statusText.setText(stage + " (" + percent + "%)");
                            }));
                } else {
                    FfmpegStabilizer.stabilize(MainActivity.this, inputUri, outputUri,
                            (stage, percent) -> runOnUiThread(() -> {
                                progressBar.setProgress(percent);
                                statusText.setText(stage + " (" + percent + "%)");
                            }));
                }
                if (Build.VERSION.SDK_INT >= 29) {
                    ContentValues done = new ContentValues();
                    done.put(MediaStore.Video.Media.IS_PENDING, 0);
                    getContentResolver().update(outputUri, done, null, null);
                }
                pendingOutputUri = null;
                runOnUiThread(() -> {
                    stopService(new Intent(MainActivity.this, StabilizeService.class));
                    running = false;
                    progressBar.setProgress(100);
                    statusText.setText("Listo. El video estabilizado esta en Movies/VisionStab.");
                    stabilizeButton.setEnabled(true);
                    refreshLatest();
                });
            } catch (Throwable t) {
                Log.e(TAG, "offline stabilization failed", t);
                try {
                    getContentResolver().delete(outputUri, null, null);
                } catch (Throwable ignored) {}
                pendingOutputUri = null;
                String ffmpegTail = FfmpegStabilizer.lastTail;
                lastErrorText = Log.getStackTraceString(t)
                        + "\n\n--- salida de ffmpeg (cola) ---\n"
                        + (ffmpegTail != null ? ffmpegTail : "");
                runOnUiThread(() -> {
                    stopService(new Intent(MainActivity.this, StabilizeService.class));
                    running = false;
                    statusText.setText("Fallo: " + t.getMessage());
                    copyErrorButton.setVisibility(View.VISIBLE);
                    stabilizeButton.setEnabled(true);
                    refreshLatest();
                });
            }
        }, "VisionStabOffline").start();
    }
}
