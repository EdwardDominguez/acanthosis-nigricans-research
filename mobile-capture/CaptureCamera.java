package org.acantosis.capture;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.Context;
import android.graphics.ImageFormat;
import android.graphics.SurfaceTexture;
import android.hardware.camera2.*;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.Looper;
import android.util.Size;
import android.view.Surface;
import android.view.TextureView;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Comparator;

final class CaptureCamera implements AutoCloseable, TextureView.SurfaceTextureListener {
    interface Listener {
        void ready();
        void captured(byte[] jpeg, long elapsedNs);
        void failure(String message);
    }

    private final Activity activity;
    private final TextureView preview;
    private final Listener listener;
    private final int minSide;
    private final int maxPixels;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private CameraDevice device;
    private CameraCaptureSession session;
    private ImageReader reader;
    private Surface surface;
    private CameraCharacteristics properties;
    private boolean active = true;
    private long started;

    CaptureCamera(Activity activity, TextureView preview, int minSide, int maxPixels, Listener listener) {
        this.activity = activity;
        this.preview = preview;
        this.minSide = minSide;
        this.maxPixels = maxPixels;
        this.listener = listener;
        preview.setSurfaceTextureListener(this);
        if (preview.isAvailable()) preview.post(() -> {
            if (active) open(preview.getSurfaceTexture());
        });
    }

    @Override public void onSurfaceTextureAvailable(SurfaceTexture texture, int width, int height) {
        open(texture);
    }

    @Override public void onSurfaceTextureSizeChanged(SurfaceTexture texture, int width, int height) {}
    @Override public void onSurfaceTextureUpdated(SurfaceTexture texture) {}
    @Override public boolean onSurfaceTextureDestroyed(SurfaceTexture texture) {
        close();
        return true;
    }

    private static long pixels(Size size) {
        return (long) size.getWidth() * size.getHeight();
    }

    @SuppressLint("MissingPermission")
    private void open(SurfaceTexture texture) {
        try {
            CameraManager manager = (CameraManager) activity.getSystemService(Context.CAMERA_SERVICE);
            String chosen = null;
            for (String id : manager.getCameraIdList()) {
                CameraCharacteristics candidate = manager.getCameraCharacteristics(id);
                if (candidate.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK) {
                    chosen = id;
                    properties = candidate;
                    break;
                }
            }
            if (chosen == null) throw new IllegalStateException("Missing rear camera");
            StreamConfigurationMap map = properties.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            if (map == null) throw new IllegalStateException("Missing stream configuration");
            Size jpeg = Arrays.stream(map.getOutputSizes(ImageFormat.JPEG))
                    .filter(size -> pixels(size) <= ImagePreparation.INPUT_PIXELS
                            && Math.min(size.getWidth(), size.getHeight()) >= minSide)
                    .max(Comparator.comparingLong(size -> pixels(size) <= maxPixels ? pixels(size) : -pixels(size)))
                    .orElseThrow(() -> new IllegalArgumentException("No compatible camera resolution."));
            Size previewSize = Arrays.stream(map.getOutputSizes(SurfaceTexture.class))
                    .filter(size -> pixels(size) <= 1920L * 1080)
                    .min(Comparator.<Size>comparingDouble(size -> Math.abs(
                                    (double) size.getWidth() / size.getHeight() - (double) jpeg.getWidth() / jpeg.getHeight()))
                            .thenComparing(Comparator.comparingLong(CaptureCamera::pixels).reversed()))
                    .orElse(new Size(640, 480));
            texture.setDefaultBufferSize(previewSize.getWidth(), previewSize.getHeight());
            preview.post(() -> {
                if (!active || preview.getWidth() == 0) return;
                android.view.ViewGroup.LayoutParams layout = preview.getLayoutParams();
                layout.height = Math.round((float) preview.getWidth() * previewSize.getWidth() / previewSize.getHeight());
                preview.setLayoutParams(layout);
            });
            surface = new Surface(texture);
            reader = ImageReader.newInstance(jpeg.getWidth(), jpeg.getHeight(), ImageFormat.JPEG, 2);
            reader.setOnImageAvailableListener(this::readImage, handler);
            manager.openCamera(chosen, new CameraDevice.StateCallback() {
                @Override public void onOpened(CameraDevice camera) {
                    if (!active) {
                        camera.close();
                        return;
                    }
                    device = camera;
                    startPreview();
                }

                @Override public void onDisconnected(CameraDevice camera) {
                    camera.close();
                    fail("The camera disconnected.");
                }

                @Override public void onError(CameraDevice camera, int code) {
                    camera.close();
                    fail("Could not open the camera.");
                }
            }, handler);
        } catch (IllegalArgumentException error) {
            fail("No camera resolution matches the selected limits.");
        } catch (CameraAccessException | RuntimeException error) {
            fail("Could not open the camera.");
        }
    }

    private void startPreview() {
        try {
            device.createCaptureSession(Arrays.asList(surface, reader.getSurface()), new CameraCaptureSession.StateCallback() {
                @Override public void onConfigured(CameraCaptureSession configured) {
                    if (!active) {
                        configured.close();
                        return;
                    }
                    session = configured;
                    try {
                        CaptureRequest.Builder request = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
                        request.addTarget(surface);
                        autofocus(request);
                        session.setRepeatingRequest(request.build(), null, handler);
                        listener.ready();
                    } catch (CameraAccessException | RuntimeException error) {
                        fail("Could not start the camera preview.");
                    }
                }

                @Override public void onConfigureFailed(CameraCaptureSession configured) {
                    configured.close();
                    fail("Could not configure the camera preview.");
                }
            }, handler);
        } catch (CameraAccessException | RuntimeException error) {
            fail("Could not start the camera preview.");
        }
    }

    private void autofocus(CaptureRequest.Builder request) {
        int[] modes = properties.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES);
        if (modes != null && Arrays.stream(modes).anyMatch(mode -> mode == CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)) {
            request.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
        }
    }

    void take() {
        if (!active || session == null || started != 0) return;
        started = System.nanoTime();
        try {
            CaptureRequest.Builder request = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
            request.addTarget(reader.getSurface());
            autofocus(request);
            int sensor = properties.get(CameraCharacteristics.SENSOR_ORIENTATION);
            request.set(CaptureRequest.JPEG_ORIENTATION, sensor);
            request.set(CaptureRequest.JPEG_QUALITY, (byte) 95);
            session.capture(request.build(), new CameraCaptureSession.CaptureCallback() {
                @Override public void onCaptureFailed(CameraCaptureSession session, CaptureRequest request, CaptureFailure failure) {
                    fail("The camera could not complete the capture.");
                }
            }, handler);
            handler.postDelayed(() -> {
                if (active && started != 0) fail("The camera took too long to deliver the JPEG.");
            }, 8000);
        } catch (CameraAccessException | RuntimeException error) {
            fail("The camera could not complete the capture.");
        }
    }

    private void readImage(ImageReader source) {
        if (!active) return;
        byte[] jpeg;
        try (Image image = source.acquireNextImage()) {
            if (image == null) return;
            ByteBuffer buffer = image.getPlanes()[0].getBuffer();
            if (buffer.remaining() > ImagePreparation.BYTE_LIMIT) {
                fail("The capture exceeds 24 MiB.");
                return;
            }
            jpeg = new byte[buffer.remaining()];
            buffer.get(jpeg);
        } catch (RuntimeException error) {
            fail("Could not read the camera JPEG.");
            return;
        }
        long duration = System.nanoTime() - started;
        close();
        listener.captured(jpeg, duration);
    }

    private void fail(String message) {
        if (!active) return;
        close();
        listener.failure(message);
    }

    @Override public void close() {
        if (!active) return;
        active = false;
        if (session != null) session.close();
        if (device != null) device.close();
        if (reader != null) reader.close();
        if (surface != null) surface.release();
    }
}
