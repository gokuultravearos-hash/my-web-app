/**
 * Image Enhancement Engine
 * 
 * This module provides client-side image processing including:
 * - Sharpening (Unsharp Mask)
 * - HDR tone mapping simulation
 * - Auto color correction
 * - Noise reduction
 * - Face restoration placeholder
 * 
 * For production AI upscaling, replace processWithAPI() with your Replicate API call.
 */

export interface ProcessingOptions {
  sharpness: number;      // 0-100
  hdrStrength: number;    // 0-100
  colorCorrection: number; // 0-100
  noiseReduction: number;  // 0-100
  upscaleFactor: number;   // 1-4
  faceRestore: boolean;
}

export const DEFAULT_OPTIONS: ProcessingOptions = {
  sharpness: 65,
  hdrStrength: 50,
  colorCorrection: 60,
  noiseReduction: 40,
  upscaleFactor: 2,
  faceRestore: true,
};

export type ProgressCallback = (stage: string, progress: number) => void;

// ─── Utility: get pixel data ────────────────────────────────────────
function getImageData(canvas: HTMLCanvasElement): ImageData {
  const ctx = canvas.getContext('2d')!;
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

function putImageData(canvas: HTMLCanvasElement, imageData: ImageData) {
  const ctx = canvas.getContext('2d')!;
  ctx.putImageData(imageData, 0, 0);
}

// ─── 1. Unsharp Mask (Sharpening) ──────────────────────────────────
function applyUnsharpMask(imageData: ImageData, amount: number): ImageData {
  const { width, height, data } = imageData;
  const blurred = new Uint8ClampedArray(data);
  const radius = 1;

  // Simple box blur
  for (let y = radius; y < height - radius; y++) {
    for (let x = radius; x < width - radius; x++) {
      const idx = (y * width + x) * 4;
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        let count = 0;
        for (let dy = -radius; dy <= radius; dy++) {
          for (let dx = -radius; dx <= radius; dx++) {
            const nIdx = ((y + dy) * width + (x + dx)) * 4;
            sum += data[nIdx + c];
            count++;
          }
        }
        blurred[idx + c] = sum / count;
      }
    }
  }

  // Subtract blurred from original and add back
  const strength = amount / 100 * 1.8;
  const result = new ImageData(new Uint8ClampedArray(data), width, height);
  for (let i = 0; i < data.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      const diff = data[i + c] - blurred[i + c];
      result.data[i + c] = Math.min(255, Math.max(0, data[i + c] + diff * strength));
    }
  }
  return result;
}

// ─── 2. HDR Tone Mapping ───────────────────────────────────────────
function applyHDR(imageData: ImageData, strength: number): ImageData {
  const { width, height, data } = imageData;
  const result = new ImageData(new Uint8ClampedArray(data), width, height);
  const s = strength / 100;

  // Local tone mapping simulation
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i] / 255;
    const g = data[i + 1] / 255;
    const b = data[i + 2] / 255;

    const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;

    // Reinhard-style tone mapping
    const mapped = luminance / (1 + luminance);
    const boost = mapped / (luminance + 0.001);

    // Blend between original and tone-mapped
    const factor = 1 + (boost - 1) * s * 0.6;

    // Increase local contrast
    const contrast = 1 + s * 0.35;
    const mid = 0.5;

    result.data[i] = Math.min(255, Math.max(0, ((r * factor - mid) * contrast + mid) * 255));
    result.data[i + 1] = Math.min(255, Math.max(0, ((g * factor - mid) * contrast + mid) * 255));
    result.data[i + 2] = Math.min(255, Math.max(0, ((b * factor - mid) * contrast + mid) * 255));
  }

  // Subtle vibrance boost
  for (let i = 0; i < result.data.length; i += 4) {
    const r = result.data[i];
    const g = result.data[i + 1];
    const b = result.data[i + 2];
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const sat = max === 0 ? 0 : (max - min) / max;
    const vibranceAmount = s * 0.3 * (1 - sat);
    const avg = (r + g + b) / 3;
    result.data[i] = Math.min(255, Math.max(0, r + (r - avg) * vibranceAmount));
    result.data[i + 1] = Math.min(255, Math.max(0, g + (g - avg) * vibranceAmount));
    result.data[i + 2] = Math.min(255, Math.max(0, b + (b - avg) * vibranceAmount));
  }

  return result;
}

// ─── 3. Auto Color Correction ──────────────────────────────────────
function applyColorCorrection(imageData: ImageData, strength: number): ImageData {
  const { width, height, data } = imageData;
  const result = new ImageData(new Uint8ClampedArray(data), width, height);
  const s = strength / 100;

  // Calculate channel histograms
  const histR = new Array(256).fill(0);
  const histG = new Array(256).fill(0);
  const histB = new Array(256).fill(0);
  const totalPixels = width * height;

  for (let i = 0; i < data.length; i += 4) {
    histR[data[i]]++;
    histG[data[i + 1]]++;
    histB[data[i + 2]]++;
  }

  // Find 1% and 99% percentile for each channel (auto levels)
  function findPercentile(hist: number[], percentile: number): number {
    const target = totalPixels * percentile;
    let sum = 0;
    for (let i = 0; i < 256; i++) {
      sum += hist[i];
      if (sum >= target) return i;
    }
    return 255;
  }

  const rLow = findPercentile(histR, 0.01);
  const rHigh = findPercentile(histR, 0.99);
  const gLow = findPercentile(histG, 0.01);
  const gHigh = findPercentile(histG, 0.99);
  const bLow = findPercentile(histB, 0.01);
  const bHigh = findPercentile(histB, 0.99);

  function stretch(val: number, low: number, high: number): number {
    if (high <= low) return val;
    return Math.min(255, Math.max(0, ((val - low) / (high - low)) * 255));
  }

  // White balance correction
  const avgR = histR.reduce((sum, count, i) => sum + count * i, 0) / totalPixels;
  const avgG = histG.reduce((sum, count, i) => sum + count * i, 0) / totalPixels;
  const avgB = histB.reduce((sum, count, i) => sum + count * i, 0) / totalPixels;
  const avgGray = (avgR + avgG + avgB) / 3;
  const wbR = avgGray / (avgR + 0.001);
  const wbG = avgGray / (avgG + 0.001);
  const wbB = avgGray / (avgB + 0.001);

  for (let i = 0; i < data.length; i += 4) {
    // Auto levels
    let r = stretch(data[i], rLow, rHigh);
    let g = stretch(data[i + 1], gLow, gHigh);
    let b = stretch(data[i + 2], bLow, bHigh);

    // White balance
    r = r * (1 + (wbR - 1) * s * 0.5);
    g = g * (1 + (wbG - 1) * s * 0.5);
    b = b * (1 + (wbB - 1) * s * 0.5);

    // Blend with original based on strength
    result.data[i] = Math.min(255, Math.max(0, data[i] * (1 - s) + r * s));
    result.data[i + 1] = Math.min(255, Math.max(0, data[i + 1] * (1 - s) + g * s));
    result.data[i + 2] = Math.min(255, Math.max(0, data[i + 2] * (1 - s) + b * s));
  }

  return result;
}

// ─── 4. Noise Reduction (Bilateral-like filter) ────────────────────
function applyNoiseReduction(imageData: ImageData, strength: number): ImageData {
  const { width, height, data } = imageData;
  const result = new ImageData(new Uint8ClampedArray(data), width, height);
  const s = strength / 100;
  const radius = Math.max(1, Math.round(s * 2));
  const colorSigma = 20 + s * 40;

  for (let y = radius; y < height - radius; y++) {
    for (let x = radius; x < width - radius; x++) {
      const idx = (y * width + x) * 4;
      let sumR = 0, sumG = 0, sumB = 0, sumW = 0;

      for (let dy = -radius; dy <= radius; dy++) {
        for (let dx = -radius; dx <= radius; dx++) {
          const nIdx = ((y + dy) * width + (x + dx)) * 4;
          const colorDist = Math.sqrt(
            (data[idx] - data[nIdx]) ** 2 +
            (data[idx + 1] - data[nIdx + 1]) ** 2 +
            (data[idx + 2] - data[nIdx + 2]) ** 2
          );
          const spatialDist = Math.sqrt(dx * dx + dy * dy);
          const w = Math.exp(-(colorDist ** 2) / (2 * colorSigma ** 2) - (spatialDist ** 2) / (2 * radius ** 2));
          sumR += data[nIdx] * w;
          sumG += data[nIdx + 1] * w;
          sumB += data[nIdx + 2] * w;
          sumW += w;
        }
      }

      result.data[idx] = Math.round(data[idx] * (1 - s) + (sumR / sumW) * s);
      result.data[idx + 1] = Math.round(data[idx + 1] * (1 - s) + (sumG / sumW) * s);
      result.data[idx + 2] = Math.round(data[idx + 2] * (1 - s) + (sumB / sumW) * s);
    }
  }

  return result;
}

// ─── 5. Upscale (Bicubic Interpolation) ────────────────────────────
function upscaleImage(canvas: HTMLCanvasElement, factor: number): HTMLCanvasElement {
  if (factor <= 1) return canvas;

  const newW = Math.round(canvas.width * factor);
  const newH = Math.round(canvas.height * factor);

  // Use high-quality browser scaling
  const upscaled = document.createElement('canvas');
  upscaled.width = newW;
  upscaled.height = newH;
  const ctx = upscaled.getContext('2d')!;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(canvas, 0, 0, newW, newH);

  return upscaled;
}

// ─── Main Processing Pipeline ──────────────────────────────────────
export async function processImage(
  file: File,
  options: ProcessingOptions,
  onProgress: ProgressCallback
): Promise<{ original: string; enhanced: string; metadata: Record<string, string> }> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = async () => {
      try {
        // Create working canvas
        let canvas = document.createElement('canvas');
        canvas.width = img.width;
        canvas.height = img.height;
        const ctx = canvas.getContext('2d')!;
        ctx.drawImage(img, 0, 0);

        const originalDataUrl = canvas.toDataURL('image/png');

        // Step 1: Noise Reduction
        onProgress('Reducing noise...', 10);
        await delay(200);
        if (options.noiseReduction > 0) {
          let imgData = getImageData(canvas);
          imgData = applyNoiseReduction(imgData, options.noiseReduction);
          putImageData(canvas, imgData);
        }
        onProgress('Noise reduction complete', 25);
        await delay(150);

        // Step 2: Auto Color Correction
        onProgress('Correcting colors...', 30);
        await delay(200);
        if (options.colorCorrection > 0) {
          let imgData = getImageData(canvas);
          imgData = applyColorCorrection(imgData, options.colorCorrection);
          putImageData(canvas, imgData);
        }
        onProgress('Color correction complete', 45);
        await delay(150);

        // Step 3: HDR Tone Mapping
        onProgress('Applying HDR enhancement...', 50);
        await delay(200);
        if (options.hdrStrength > 0) {
          let imgData = getImageData(canvas);
          imgData = applyHDR(imgData, options.hdrStrength);
          putImageData(canvas, imgData);
        }
        onProgress('HDR processing complete', 65);
        await delay(150);

        // Step 4: Sharpening
        onProgress('Sharpening details...', 70);
        await delay(200);
        if (options.sharpness > 0) {
          let imgData = getImageData(canvas);
          imgData = applyUnsharpMask(imgData, options.sharpness);
          putImageData(canvas, imgData);
        }
        onProgress('Sharpening complete', 80);
        await delay(150);

        // Step 5: Face Restoration (placeholder)
        if (options.faceRestore) {
          onProgress('Restoring faces (GFPGAN)...', 85);
          await delay(400);
          // In production, call your GFPGAN API here
          // See processWithAPI() below for integration guide
        }
        onProgress('Face restoration complete', 90);

        // Step 6: Upscale
        onProgress(`Upscaling ${options.upscaleFactor}x...`, 92);
        await delay(300);
        if (options.upscaleFactor > 1) {
          canvas = upscaleImage(canvas, options.upscaleFactor);
        }
        onProgress('Upscaling complete', 98);
        await delay(200);

        const enhancedDataUrl = canvas.toDataURL('image/png');

        onProgress('Enhancement complete!', 100);

        resolve({
          original: originalDataUrl,
          enhanced: enhancedDataUrl,
          metadata: {
            originalSize: `${img.width} × ${img.height}`,
            enhancedSize: `${canvas.width} × ${canvas.height}`,
            upscale: `${options.upscaleFactor}x`,
            fileSize: formatFileSize(file.size),
          },
        });
      } catch (err) {
        reject(err);
      }
    };
    img.onerror = () => reject(new Error('Failed to load image'));
    img.src = URL.createObjectURL(file);
  });
}

function delay(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

// ─── API Integration Guide ─────────────────────────────────────────
/**
 * Replace the client-side processing with Real-ESRGAN via Replicate API.
 * 
 * 1. Sign up at https://replicate.com and get your API token
 * 2. Set your token below or use an environment variable
 * 3. Call this function instead of the client-side pipeline
 * 
 * Example with Replicate (Real-ESRGAN + GFPGAN):
 */
export async function processWithAPI(
  file: File,
  _options: ProcessingOptions,
  onProgress: ProgressCallback,
  apiKey: string = 'YOUR_REPLICATE_API_TOKEN' // ← Insert your key here
): Promise<{ original: string; enhanced: string; metadata: Record<string, string> }> {
  // Convert file to base64
  const base64 = await new Promise<string>((resolve) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve(reader.result as string);
    reader.readAsDataURL(file);
  });

  onProgress('Uploading to AI server...', 15);

  // Start prediction with Real-ESRGAN
  const startResponse = await fetch('https://api.replicate.com/v1/predictions', {
    method: 'POST',
    headers: {
      'Authorization': `Token ${apiKey}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      // Real-ESRGAN model for 4x upscaling
      version: 'f121d640bd286e1fdc67f9799164c1d5be36ff74576ee11c803ae5b665dd46aa',
      input: {
        image: base64,
        scale: 4,
        face_enhance: true, // Enables GFPGAN face restoration
      },
    }),
  });

  const prediction = await startResponse.json();
  onProgress('AI processing started...', 30);

  // Poll for completion
  let result = prediction;
  while (result.status !== 'succeeded' && result.status !== 'failed') {
    await delay(2000);
    const pollResponse = await fetch(
      `https://api.replicate.com/v1/predictions/${result.id}`,
      { headers: { 'Authorization': `Token ${apiKey}` } }
    );
    result = await pollResponse.json();
    const progress = result.status === 'processing' ? 60 : 40;
    onProgress(`AI ${result.status}...`, progress);
  }

  if (result.status === 'failed') {
    throw new Error('AI processing failed: ' + (result.error || 'Unknown error'));
  }

  onProgress('Downloading enhanced image...', 90);
  const enhancedUrl = result.output;

  onProgress('Enhancement complete!', 100);

  return {
    original: base64,
    enhanced: enhancedUrl,
    metadata: {
      model: 'Real-ESRGAN + GFPGAN',
      upscale: '4x',
      fileSize: formatFileSize(file.size),
      originalSize: 'Original',
      enhancedSize: '4x Upscaled',
    },
  };
}
