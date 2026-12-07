package org.acantosis.demo;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.os.Bundle;
import android.widget.*;
import java.io.*;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity {
    private static final int PICK_IMAGE = 1;
    private static final int MAX_BYTES = 12 * 1024 * 1024;
    private static final long MAX_PIXELS = 8_000_000;
    private static final String[] MODELS = {"mixed.onnx", "reference.ort"};
    private static final String[] CLASSES = {
            "Acanthosis nigricans", "Confluent and reticulated papillomatosis",
            "Healthy skin", "Terra firma-forme dermatosis (TFFD)"
    };
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private Spinner model;
    private Button synthetic;
    private Button picker;
    private TextView status;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        ScrollView scroll = new ScrollView(this);
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        int padding = (int) (24 * getResources().getDisplayMetrics().density);
        layout.setPadding(padding, padding, padding, padding);
        scroll.addView(layout);
        setContentView(scroll);

        TextView title = new TextView(this);
        title.setText("Skin Texture");
        title.setTextSize(30);
        layout.addView(title);
        TextView description = new TextView(this);
        description.setText("Research prototype. Analysis runs on the device. "
                + "Use the synthetic sample or an authorized test JPEG.");
        layout.addView(description);

        model = new Spinner(this);
        ArrayAdapter<String> options = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item,
                new String[]{"Mixed INT8/FP32 ONNX", "FP32 ORT reference"});
        options.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        model.setAdapter(options);
        layout.addView(model);

        synthetic = new Button(this);
        synthetic.setText("Analyze synthetic sample");
        synthetic.setOnClickListener(view -> analyze(null));
        layout.addView(synthetic);

        picker = new Button(this);
        picker.setText("Choose test JPEG");
        picker.setOnClickListener(view -> {
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("image/jpeg");
            intent.putExtra(Intent.EXTRA_LOCAL_ONLY, true);
            try {
                startActivityForResult(intent, PICK_IMAGE);
            } catch (android.content.ActivityNotFoundException error) {
                status.setText("The file picker is unavailable.");
            }
        });
        layout.addView(picker);

        status = new TextView(this);
        status.setTextSize(18);
        status.setAccessibilityLiveRegion(android.view.View.ACCESSIBILITY_LIVE_REGION_POLITE);
        status.setText("Select an image to begin.");
        layout.addView(status);
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request == PICK_IMAGE && result == RESULT_OK && data != null && data.getData() != null) {
            analyze(data.getData());
        }
    }

    private void setBusy(boolean busy) {
        for (android.view.View view : new android.view.View[]{model, synthetic, picker}) {
            view.setEnabled(!busy);
        }
    }

    private void analyze(android.net.Uri uri) {
        int modelIndex = model.getSelectedItemPosition();
        String modelLabel = model.getSelectedItem().toString();
        setBusy(true);
        status.setText("Analyzing on the device…");
        worker.execute(() -> {
            String outcome;
            try {
                byte[] jpeg = uri == null ? syntheticJpeg() : readSelectedImage(uri);
                outcome = analyzeJpeg(jpeg, modelLabel, modelIndex == 1, uri == null,
                        () -> getAssets().open(MODELS[modelIndex]));
            } catch (IOException | SecurityException error) {
                outcome = "Could not open the file. Select an authorized local JPEG.";
            } catch (IllegalArgumentException error) {
                outcome = error.getMessage();
            } catch (RuntimeException error) {
                outcome = "Could not prepare the image for on-device analysis.";
            }
            String message = outcome;
            runOnUiThread(() -> {
                if (isDestroyed()) return;
                status.setText(message);
                setBusy(false);
            });
        });
    }

    private byte[] readSelectedImage(android.net.Uri uri) throws IOException {
        if (!"content".equals(uri.getScheme())) throw new IOException("Unsupported URI scheme");
        try (InputStream stream = getContentResolver().openInputStream(uri)) {
            return read(stream, MAX_BYTES);
        }
    }

    interface ModelSource {
        InputStream open() throws IOException;
    }

    static String analyzeJpeg(byte[] jpeg, String modelLabel, boolean ort, boolean synthetic,
                              ModelSource modelSource) {
        final float[] tensor;
        try {
            checkJpeg(jpeg);
            tensor = AnMobileValidation.preprocess(jpeg);
        } catch (IllegalArgumentException error) {
            return "Invalid image. Use a valid JPEG of at least 224 × 224 pixels and at most 8 megapixels.";
        }

        final InputStream modelStream;
        try {
            modelStream = modelSource.open();
        } catch (IOException error) {
            return "Model unavailable. Select the other model or reinstall the APK.";
        }

        try (InputStream asset = modelStream;
             OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            OrtEnvironment env = OrtEnvironment.getEnvironment();
            options.setIntraOpNumThreads(2);
            options.setInterOpNumThreads(1);
            if (ort) options.addConfigEntry("session.load_model_format", "ORT");
            try (OrtSession session = env.createSession(read(asset, MAX_BYTES), options)) {
                float[] logits = AnMobileValidation.infer(env, session, tensor);
                if (logits.length != CLASSES.length) throw new IllegalStateException("Model output shape");
                StringBuilder result = new StringBuilder(modelLabel).append('\n');
                if (synthetic) result.append("Synthetic sample\n");
                result.append("\nExperimental scores\n");
                for (int i = 0; i < logits.length; i++) {
                    if (!Float.isFinite(logits[i])) throw new IllegalStateException("Model output");
                    result.append(String.format(new Locale("es", "MX"), "%s  %.3f%n", CLASSES[i], logits[i]));
                }
                return result.append("\nThese are raw model outputs (logits) without clinical calibration. "
                        + "They are not probabilities and do not diagnose or rule out acanthosis nigricans or diabetes.")
                        .toString();
            }
        } catch (Exception | LinkageError error) {
            return "On-device model execution failed. Try the fallback model or try again.";
        }
    }

    private static byte[] read(InputStream stream, int limit) throws IOException {
        if (stream == null) throw new IOException("Missing stream");
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        byte[] buffer = new byte[16384];
        for (int count; (count = stream.read(buffer)) != -1;) {
            if (count > limit - output.size()) throw new IllegalArgumentException("The file exceeds 12 MiB.");
            output.write(buffer, 0, count);
        }
        return output.toByteArray();
    }

    private static void checkJpeg(byte[] jpeg) {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length, bounds);
        if (!"image/jpeg".equals(bounds.outMimeType) || bounds.outWidth < 224 || bounds.outHeight < 224
                || (long) bounds.outWidth * bounds.outHeight > MAX_PIXELS) {
            throw new IllegalArgumentException("Use a valid JPEG of at least 224 × 224 pixels and at most 8 megapixels.");
        }
    }

    static byte[] syntheticJpeg() {
        return syntheticJpeg(352, 288);
    }

    static byte[] syntheticJpeg(int width, int height) {
        Bitmap bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
        try {
            for (int y = 0; y < bitmap.getHeight(); y++) {
                for (int x = 0; x < bitmap.getWidth(); x++) {
                    int shade = ((x / 17 + y / 13) % 2) * 40;
                    bitmap.setPixel(x, y, Color.rgb(100 + shade, 139 + shade, 151 + shade));
                }
            }
            ByteArrayOutputStream output = new ByteArrayOutputStream();
            if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 90, output)) {
                throw new IllegalStateException("Synthetic JPEG encoding");
            }
            return output.toByteArray();
        } finally {
            bitmap.recycle();
        }
    }

    @Override protected void onDestroy() {
        worker.shutdown();
        super.onDestroy();
    }
}
