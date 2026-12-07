package org.acantosis.capture;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.text.InputType;
import android.view.TextureView;
import android.view.View;
import android.widget.*;
import java.io.*;
import java.util.Locale;
import java.util.StringJoiner;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity {
    private static final int PICK_IMAGE = 1;
    private static final int CAMERA_PERMISSION = 2;
    private static final Locale DISPLAY_LOCALE = new Locale("es", "MX");
    private static final String[] MODELS = {"mixed.onnx", "reference.ort"};
    private static final String[] CLASSES = {
            "Acanthosis nigricans", "Confluent and reticulated papillomatosis",
            "Healthy skin", "Terra firma-forme dermatosis (TFFD)"
    };

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private TextureView preview;
    private Button shutter;
    private Button cancel;
    private Button cameraButton;
    private Button gallery;
    private Button synthetic;
    private Spinner model;
    private EditText minimum;
    private EditText maximum;
    private TextView status;
    private LinearLayout controls;
    private CaptureCamera camera;
    private boolean busy;

    private static final class Settings {
        final int minSide;
        final int maxPixels;
        final int model;
        final String label;

        Settings(int minSide, int maxPixels, int model, String label) {
            this.minSide = minSide;
            this.maxPixels = maxPixels;
            this.model = model;
            this.label = label;
        }
    }

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        ScrollView scroll = new ScrollView(this);
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        int padding = (int) (18 * getResources().getDisplayMetrics().density);
        layout.setPadding(padding, padding, padding, padding);
        scroll.addView(layout);
        setContentView(scroll);

        TextView title = text("Skin Texture", 30);
        layout.addView(title);
        layout.addView(text("Research prototype. Photos are analyzed on this device.", 16));

        controls = new LinearLayout(this);
        controls.setOrientation(LinearLayout.VERTICAL);
        layout.addView(controls);
        model = new Spinner(this);
        ArrayAdapter<String> options = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item,
                new String[]{"Mixed INT8/FP32 ONNX", "FP32 ORT reference"});
        options.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        model.setAdapter(options);
        controls.addView(model);

        minimum = resolutionField(controls, "Minimum short side (224–1024 px)", "224", 104);
        maximum = resolutionField(controls, "Maximum prepared image size (1–8 MP)", "8", 105);

        cameraButton = button(controls, "Take photo", view -> requestCamera());
        gallery = button(controls, "Choose from gallery", view -> selectImage());
        synthetic = button(controls, "Analyze synthetic sample", view -> {
            Settings config = settings();
            if (config != null) analyze(null, null, true, -1, config);
        });

        status = text("Choose how to start analysis.", 16);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        layout.addView(status);

        preview = new TextureView(this);
        preview.setContentDescription("Camera preview");
        layout.addView(preview, new LinearLayout.LayoutParams(-1, padding * 14));
        shutter = button(layout, "Capture and analyze", view -> {
            if (camera == null) return;
            shutter.setEnabled(false);
            status.setText("Capturing…");
            camera.take();
        });
        cancel = button(layout, "Cancel camera", view -> closeCamera("Capture canceled."));
        showPreview(false);
    }

    private TextView text(String value, int sp) {
        TextView view = new TextView(this);
        view.setText(value);
        view.setTextSize(sp);
        return view;
    }

    private EditText resolutionField(LinearLayout layout, String label, String value, int id) {
        TextView caption = text(label, 14);
        caption.setLabelFor(id);
        layout.addView(caption);
        EditText field = new EditText(this);
        field.setId(id);
        field.setSingleLine();
        field.setInputType(InputType.TYPE_CLASS_NUMBER);
        field.setText(value);
        layout.addView(field);
        return field;
    }

    private Button button(LinearLayout layout, String label, View.OnClickListener action) {
        Button button = new Button(this);
        button.setText(label);
        button.setOnClickListener(action);
        layout.addView(button);
        return button;
    }

    private Settings settings() {
        try {
            int min = Integer.parseInt(minimum.getText().toString());
            int max = Integer.parseInt(maximum.getText().toString());
            if (min < 224 || min > 1024 || max < 1 || max > 8 || (long) min * min > max * 1_000_000L) {
                throw new NumberFormatException();
            }
            return new Settings(min, max * 1_000_000, model.getSelectedItemPosition(), model.getSelectedItem().toString());
        } catch (NumberFormatException error) {
            status.setText("Enter supported limits: minimum 224 to 1024 px and maximum 1 to 8 MP.");
            return null;
        }
    }

    private void requestCamera() {
        if (settings() == null) return;
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, CAMERA_PERMISSION);
            return;
        }
        openCamera();
    }

    @Override public void onRequestPermissionsResult(int request, String[] permissions, int[] grants) {
        super.onRequestPermissionsResult(request, permissions, grants);
        if (request != CAMERA_PERMISSION) return;
        if (grants.length > 0 && grants[0] == PackageManager.PERMISSION_GRANTED) {
            openCamera();
        } else {
            status.setText("Camera permission is required. You can choose a JPEG from the gallery.");
        }
    }

    private void openCamera() {
        Settings config = settings();
        if (busy || config == null) return;
        setBusy(true);
        showPreview(true);
        status.setText("Opening camera…");
        shutter.setEnabled(false);
        camera = new CaptureCamera(this, preview, config.minSide, config.maxPixels, new CaptureCamera.Listener() {
            @Override public void ready() {
                status.setText("Frame the image and tap Capture and analyze.");
                shutter.setEnabled(true);
                preview.requestRectangleOnScreen(new android.graphics.Rect(0, 0, preview.getWidth(),
                        preview.getHeight()), false);
            }

            @Override public void captured(byte[] jpeg, long elapsedNs) {
                closeCamera(null);
                analyze(null, jpeg, false, elapsedNs, config);
            }

            @Override public void failure(String message) {
                closeCamera(message);
            }
        });
    }

    private void showPreview(boolean visible) {
        int visibility = visible ? View.VISIBLE : View.GONE;
        for (View view : new View[]{preview, shutter, cancel}) view.setVisibility(visibility);
        controls.setVisibility(visible ? View.GONE : View.VISIBLE);
    }

    private void closeCamera(String message) {
        if (camera != null) camera.close();
        camera = null;
        showPreview(false);
        setBusy(false);
        if (message != null) status.setText(message);
    }

    private void selectImage() {
        if (settings() == null) return;
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("image/*");
        intent.putExtra(Intent.EXTRA_LOCAL_ONLY, true);
        try {
            startActivityForResult(intent, PICK_IMAGE);
        } catch (android.content.ActivityNotFoundException error) {
            status.setText("The file picker is unavailable.");
        }
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != PICK_IMAGE || result != RESULT_OK || data == null || data.getData() == null) return;
        Settings config = settings();
        if (config != null) analyze(data.getData(), null, false, -1, config);
    }

    private void setBusy(boolean value) {
        busy = value;
        for (View view : new View[]{model, minimum, maximum, cameraButton, gallery, synthetic}) {
            view.setEnabled(!value);
        }
    }

    private void analyze(Uri uri, byte[] capture, boolean sample, long captureNs, Settings config) {
        setBusy(true);
        status.setText("Preparing and analyzing on the device…");
        worker.execute(() -> {
            String outcome;
            try {
                byte[] jpeg = sample ? syntheticJpeg() : capture != null ? capture : readSelectedImage(uri);
                outcome = runAnalysis(jpeg, config, sample, captureNs);
            } catch (IOException | SecurityException error) {
                outcome = "Could not open the file. Select an authorized local JPEG.";
            } catch (IllegalArgumentException error) {
                outcome = error.getMessage();
            } catch (RuntimeException | OutOfMemoryError error) {
                outcome = "Could not prepare the image. Try a lower-resolution JPEG.";
            }
            String message = outcome;
            runOnUiThread(() -> {
                if (isDestroyed()) return;
                status.setText(message);
                status.requestRectangleOnScreen(new android.graphics.Rect(0, 0, status.getWidth(), 90), false);
                setBusy(false);
            });
        });
    }

    private byte[] readSelectedImage(Uri uri) throws IOException {
        if (uri == null || !"content".equals(uri.getScheme())) throw new IOException("Unsupported URI");
        try (InputStream stream = getContentResolver().openInputStream(uri)) {
            return read(stream);
        }
    }

    private String runAnalysis(byte[] jpeg, Settings config, boolean sample, long captureNs) {
        long preparationStart = System.nanoTime();
        final ImagePreparation prepared;
        final float[] tensor;
        try {
            prepared = ImagePreparation.prepare(jpeg, config.minSide, config.maxPixels);
            tensor = AnMobileValidation.preprocess(prepared.jpeg);
        } catch (IllegalArgumentException error) {
            return error.getMessage();
        } catch (IOException error) {
            return "Could not read the orientation or prepare the JPEG.";
        }
        long prepareNs = System.nanoTime() - preparationStart;

        final InputStream modelStream;
        try {
            modelStream = getAssets().open(MODELS[config.model]);
        } catch (IOException error) {
            return "Model unavailable. Select the other model or reinstall the APK.";
        }

        long setupStart = System.nanoTime();
        try (InputStream stream = modelStream;
             OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            OrtEnvironment env = OrtEnvironment.getEnvironment();
            options.setIntraOpNumThreads(2);
            options.setInterOpNumThreads(1);
            if (config.model == 1) options.addConfigEntry("session.load_model_format", "ORT");
            try (OrtSession session = env.createSession(read(stream), options)) {
                long setupNs = System.nanoTime() - setupStart;
                long inferenceStart = System.nanoTime();
                float[] logits = AnMobileValidation.infer(env, session, tensor);
                long inferenceNs = System.nanoTime() - inferenceStart;
                String result = formatScores(logits);
                return config.label + (sample ? "\nSynthetic sample" : "") + "\n"
                        + String.format(DISPLAY_LOCALE, "JPEG %d × %d, EXIF %d → %d × %d%n",
                                prepared.width, prepared.height, prepared.orientation,
                                prepared.outputWidth, prepared.outputHeight)
                        + "\n" + result
                        + "\n" + (captureNs < 0 ? "Capture: not applicable\n" : time("Capture", captureNs))
                        + time("Preparation", prepareNs) + time("Model loading", setupNs)
                        + time("Inference", inferenceNs);
            }
        } catch (Exception | LinkageError error) {
            return "On-device model execution failed. Try the fallback model or try again.";
        }
    }

    private static String time(String label, long elapsedNs) {
        return String.format(DISPLAY_LOCALE, "%s: %.2f ms%n", label, elapsedNs / 1_000_000.0);
    }

    static String formatScores(float[] logits) {
        if (logits.length != CLASSES.length) throw new IllegalStateException("Model output shape");
        float max = -Float.MAX_VALUE;
        for (float logit : logits) {
            if (!Float.isFinite(logit)) throw new IllegalStateException("Model output");
            max = Math.max(logit, max);
        }
        StringBuilder result = new StringBuilder("Experimental scores\n");
        StringJoiner labels = new StringJoiner(" / ");
        int leaders = 0;
        for (int i = 0; i < logits.length; i++) {
            result.append(String.format(DISPLAY_LOCALE, "%s  %.3f%n", CLASSES[i], logits[i]));
            if (logits[i] == max) {
                leaders++;
                labels.add(CLASSES[i]);
            }
        }
        result.append(leaders > 1 ? "Tie for highest score: " : "Highest score: ").append(labels);
        return result.append("\n\nRaw model outputs (logits). They are not probabilities and do not diagnose "
                + "or rule out acanthosis nigricans or diabetes.\n").toString();
    }

    private static byte[] read(InputStream stream) throws IOException {
        if (stream == null) throw new IOException("Missing stream");
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        byte[] buffer = new byte[16384];
        for (int count; (count = stream.read(buffer)) != -1;) {
            if (count > ImagePreparation.BYTE_LIMIT - output.size()) {
                throw new IllegalArgumentException("The file exceeds 24 MiB.");
            }
            output.write(buffer, 0, count);
        }
        return output.toByteArray();
    }

    static byte[] syntheticJpeg() {
        Bitmap bitmap = Bitmap.createBitmap(352, 288, Bitmap.Config.ARGB_8888);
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

    @Override protected void onPause() {
        if (camera != null) closeCamera("Camera preview closed.");
        super.onPause();
    }

    @Override protected void onDestroy() {
        if (camera != null) camera.close();
        worker.shutdown();
        super.onDestroy();
    }
}
