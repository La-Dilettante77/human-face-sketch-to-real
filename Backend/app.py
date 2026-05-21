import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import sys
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

# Add sketch2face module to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask_cors import CORS
from flask import Flask, jsonify, request, send_from_directory
import base64
import io
import numpy as np
import time
import torch
import torchvision.transforms as transforms
from PIL import Image
from flask_restful import Resource, Api, reqparse

from sketch2face.models.models import create_model
from sketch2face.util.util import tensor2im

app = Flask(__name__)
api = Api(app)
CORS(app)


class Sketch2FaceOptions:
    """Mimics argparse options for Sketch2Face model."""
    def __init__(self):
        # Model
        self.model = 'pix2pixHD'
        self.name = 'pretrained'
        self.checkpoints_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints')
        self.which_epoch = 'latest'
        self.isTrain = False
        self.verbose = False

        # GPU
        self.gpu_ids = [0] if torch.cuda.is_available() else []
        self.gpu_ids_str = '0' if torch.cuda.is_available() else '-1'

        # Architecture
        self.netG = 'dual'
        self.ngf = 48
        self.n_downsample_global = 4
        self.n_blocks_global = 9
        self.n_blocks_local = 3
        self.n_local_enhancers = 1
        self.norm = 'instance'
        self.use_dropout = False
        self.data_type = 32
        self.fp16 = False
        self.local_rank = 0

        # Input/Output
        self.batchSize = 1
        self.loadSize = 256
        self.fineSize = 256
        self.label_nc = 0
        self.input_nc = 3
        self.output_nc = 3
        self.no_instance = True
        self.instance_feat = False
        self.label_feat = False
        self.feat_num = 3
        self.n_downsample_E = 4
        self.nef = 16
        self.n_clusters = 10

        # Transform
        self.resize_or_crop = 'scale_width'
        self.serial_batches = True
        self.no_flip = True
        self.nThreads = 1
        self.max_dataset_size = float("inf")
        self.degree = 0
        self.offset_x = 0
        self.offset_y = 0

        # Display
        self.display_winsize = 512
        self.tf_log = False

        # SAP
        self.sap_branches = [1, 5, 9, 13]
        self.sap_branches_str = '1,5,9,13'
        self.gfm_layers = [0, 1, 2, 3]
        self.gfm_layers_str = '0,1,2,3'

        # Deform
        self.deform = True
        self.gfm = True
        self.mix_sketch = False
        self.use_class_feat = True

        # Training (not used in inference)
        self.continue_train = False
        self.debug = False
        self.niter_fix_global = 0
        self.load_features = False
        self.pool_size = 0

        # Test
        self.phase = 'test'
        self.ntest = float("inf")
        self.results_dir = './results'
        self.aspect_ratio = 1.0
        self.how_many = -1
        self.cluster_path = 'features_clustered_010.npy'
        self.use_encoded_image = False
        self.export_onnx = None
        self.engine = None
        self.onnx = None
        self.no_html = True
        self.vis_feat = False

        # Loss (not used in inference)
        self.no_lsgan = False
        self.no_ganFeat_loss = True
        self.no_vgg_loss = True
        self.no_gen_ganFeat_loss = True
        self.lambda_feat = 10
        self.use_edge_penalty = False
        self.lambda_ep1 = 1
        self.lambda_ep2 = 1
        self.lambda_ep3 = 1

    def parse(self, save=True):
        return self


def load_sketch2face_model():
    """Load the Sketch2Face model with pre-trained weights."""
    opt = Sketch2FaceOptions()

    # Set CUDA device
    if torch.cuda.is_available():
        torch.cuda.set_device(opt.gpu_ids[0])

    model = create_model(opt)
    print('* Sketch2Face Model Loaded')
    return model, opt


def preprocess_sketch(image, target_size=256):
    """Preprocess a PIL Image for Sketch2Face inference."""
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Resize to target size
    w, h = image.size
    new_w = target_size
    new_h = int(target_size * h / w)
    image = image.resize((new_w, new_h), Image.BOX)

    # Center crop to square
    w, h = image.size
    left = (w - target_size) // 2
    top = (h - target_size) // 2
    image = image.crop((left, top, left + target_size, top + target_size))

    # The pretrained Sketch2Face model expects a white canvas with dark strokes.
    # Some frontends/export paths produce black-background sketches, so normalize
    # that polarity here before converting to a tensor.
    gray = image.convert('L')
    gray_np = np.array(gray)
    if gray_np.mean() < 127:
        gray = Image.fromarray(255 - gray_np)
    image = Image.merge('RGB', (gray, gray, gray))

    # Convert to tensor and normalize to [-1, 1]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    tensor = transform(image).unsqueeze(0)  # [1, 3, 256, 256]
    return tensor


# Load model at startup
print('Loading Sketch2Face model...')
model, opt = load_sketch2face_model()


class Predict(Resource):
    def post(self):
        json_data = request.get_json()
        img_data = json_data['Image']

        image = base64.b64decode(str(img_data))
        save_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
        os.makedirs(save_folder, exist_ok=True)

        # Save the input sketch
        with open(os.path.join(save_folder, 'sketch.png'), 'wb') as f:
            f.write(image)

        img = Image.open(io.BytesIO(image))

        # Preprocess
        sketch_tensor = preprocess_sketch(img, target_size=256)

        if torch.cuda.is_available():
            sketch_tensor = sketch_tensor.cuda()

        # For Sketch2Face, sketch_deform is the same as sketch at inference time
        sketch_deform_tensor = sketch_tensor.clone()

        # Create a dummy photo tensor (not used in inference but required by API)
        photo_tensor = torch.zeros_like(sketch_tensor)

        # Run inference
        with torch.no_grad():
            model_output = model.inference(sketch_tensor, photo_tensor, sketch_deform_tensor)

        # Get the generated image
        fake_image = model_output['fake_image']
        output_numpy = tensor2im(fake_image.data[0])

        # Save output
        output_img = Image.fromarray(output_numpy)
        output_path = os.path.join(save_folder, 'output.png')
        output_img.save(output_path)

        # Create a smaller version
        small_img = output_img.resize((50, 50))
        small_img.save(os.path.join(save_folder, 'new_output.png'))

        # Encode to base64
        with open(output_path, 'rb') as image_file:
            encoded_string = base64.b64encode(image_file.read())

        outputdata = {
            "Image": str(encoded_string),
        }

        return outputdata


class Sketchify(Resource):
    def post(self):
        try:
            json_data = request.get_json()
            if 'Image' not in json_data:
                return {"error": "Missing 'Image' key in request"}, 400

            import cv2

            img_data = base64.b64decode(json_data['Image'])
            img = Image.open(io.BytesIO(img_data)).convert('RGB')
            img = img.resize((256, 256))
            img_np = np.array(img)

            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 120, 150)

            generate_for_model = json_data.get('generate_for_model', False)

            if generate_for_model:
                result_img = Image.fromarray(edges)
            else:
                inverted = cv2.bitwise_not(edges)
                result_img = Image.fromarray(inverted)

            # Convert to base64
            buffered = io.BytesIO()
            result_img.save(buffered, format="PNG")
            encoded_img = base64.b64encode(buffered.getvalue()).decode("utf-8")

            return {"Image": encoded_img}

        except Exception as e:
            return {"error": str(e)}, 500


api.add_resource(Predict, '/predict')
api.add_resource(Sketchify, '/sketchify')


@app.route('/')
def index():
    return '''<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sketch2Face - 素描转人脸</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: system-ui, sans-serif; background: #1a1a2e; color: #eee; min-height: 100vh; display: flex; flex-direction: column; align-items: center; }
h1 { margin: 24px 0 8px; font-size: 28px; color: #e94560; }
p.sub { color: #888; margin-bottom: 20px; }
.container { display: flex; gap: 32px; flex-wrap: wrap; justify-content: center; padding: 0 20px; }
.panel { background: #16213e; border-radius: 12px; padding: 20px; display: flex; flex-direction: column; align-items: center; }
.panel h2 { margin-bottom: 12px; font-size: 16px; color: #0f3460; background: #e94560; padding: 4px 16px; border-radius: 20px; }
canvas { border: 2px dashed #444; border-radius: 8px; cursor: crosshair; background: #fff; }
.controls { margin-top: 12px; display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; }
button { padding: 8px 20px; border: none; border-radius: 6px; cursor: pointer; font-size: 14px; font-weight: 600; transition: all .2s; }
.btn-primary { background: #e94560; color: #fff; }
.btn-primary:hover { background: #c73650; }
.btn-primary:disabled { background: #555; cursor: not-allowed; }
.btn-secondary { background: #0f3460; color: #eee; }
.btn-secondary:hover { background: #1a4a8a; }
#resultImg { max-width: 256px; max-height: 256px; border-radius: 8px; display: none; }
.placeholder { width: 256px; height: 256px; border: 2px dashed #444; border-radius: 8px; display: flex; align-items: center; justify-content: center; color: #555; font-size: 14px; }
.or { display: flex; align-items: center; gap: 8px; margin: 12px 0; color: #666; font-size: 13px; }
.or::before, .or::after { content: ""; height: 1px; flex: 1; background: #333; }
.file-label { display: inline-block; padding: 8px 20px; background: #0f3460; color: #eee; border-radius: 6px; cursor: pointer; font-size: 14px; font-weight: 600; }
.file-label:hover { background: #1a4a8a; }
input[type=file] { display: none; }
.spinner { display: none; width: 256px; height: 256px; align-items: center; justify-content: center; }
.spinner.active { display: flex; }
.spinner::after { content: ""; width: 40px; height: 40px; border: 4px solid #333; border-top-color: #e94560; border-radius: 50%; animation: spin 0.8s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
.size-label { color: #888; font-size: 12px; margin-top: 4px; }
</style>
</head>
<body>
<h1>Sketch2Face</h1>
<p class="sub">Draw a face sketch or upload an image, then click Generate</p>
<div class="container">
  <div class="panel">
    <h2>Input Sketch</h2>
    <canvas id="canvas" width="256" height="256"></canvas>
    <p class="size-label">256 x 256</p>
    <div class="controls">
      <button class="btn-secondary" onclick="clearCanvas()">Clear</button>
      <button class="btn-primary" id="generateBtn" onclick="generate()">Generate</button>
    </div>
    <div class="or">or</div>
    <label class="file-label" for="fileInput">Upload Image</label>
    <input type="file" id="fileInput" accept="image/*" onchange="handleFile(event)">
  </div>
  <div class="panel">
    <h2>Result</h2>
    <div class="placeholder" id="placeholder">Result will appear here</div>
    <div class="spinner" id="spinner"></div>
    <img id="resultImg" alt="result">
  </div>
</div>
<script>
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
let drawing = false;

ctx.fillStyle = "#fff";
ctx.fillRect(0, 0, 256, 256);
ctx.strokeStyle = "#000";
ctx.lineWidth = 3;
ctx.lineCap = "round";
ctx.lineJoin = "round";

canvas.addEventListener("mousedown", e => { drawing = true; ctx.beginPath(); ctx.moveTo(e.offsetX, e.offsetY); });
canvas.addEventListener("mousemove", e => { if (drawing) { ctx.lineTo(e.offsetX, e.offsetY); ctx.stroke(); } });
canvas.addEventListener("mouseup", () => drawing = false);
canvas.addEventListener("mouseleave", () => drawing = false);

function clearCanvas() {
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, 256, 256);
}

function handleFile(e) {
  const file = e.target.files[0];
  if (!file) return;
  const img = new Image();
  img.onload = () => { ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, 256, 256); ctx.drawImage(img, 0, 0, 256, 256); };
  img.src = URL.createObjectURL(file);
}

async function generate() {
  const btn = document.getElementById("generateBtn");
  btn.disabled = true;
  document.getElementById("placeholder").style.display = "none";
  document.getElementById("resultImg").style.display = "none";
  document.getElementById("spinner").classList.add("active");

  const dataUrl = canvas.toDataURL("image/png");
  const base64 = dataUrl.split(",")[1];

  try {
    const resp = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ Image: base64 })
    });
    const json = await resp.json();
    let imgData = json.Image;
    if (imgData.startsWith("b'")) imgData = imgData.slice(2, -1);
    document.getElementById("resultImg").src = "data:image/png;base64," + imgData;
    document.getElementById("resultImg").style.display = "block";
  } catch (err) {
    alert("Error: " + err.message);
    document.getElementById("placeholder").style.display = "flex";
  } finally {
    document.getElementById("spinner").classList.remove("active");
    btn.disabled = false;
  }
}
</script>
</body>
</html>'''


if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, port=4000, host='0.0.0.0')
