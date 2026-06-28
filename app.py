from flask import Flask, render_template, Response, request, session
from ultralytics import YOLO
import math
import os
from flask_wtf import FlaskForm
from wtforms import FileField, SubmitField
from werkzeug.utils import secure_filename
from wtforms.validators import InputRequired
import cv2
import json
import argparse
import sys
from pathlib import Path
from ultralytics.utils.checks import print_args
from utils.general import update_options


# Initialize paths
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))
app = Flask(__name__)

model = YOLO('YOLO-Weights/daun.pt')
app.config['SECRET_KEY'] = 'secret_key'
app.config['UPLOAD_FOLDER'] = 'static/files'
uploads_dir = os.path.join(app.instance_path, 'uploads')
os.makedirs(uploads_dir, exist_ok=True)

# Tambahkan rekomendasi penanggulangan penyakit dalam dictionary
# Recommendations for disease treatment
RECOMMENDATIONS = {
    'antraknosa': 'Penanggulangan: Gunakan fungisida dan buang bagian tanaman yang terinfeksi.',
    'berlubang': 'Penanggulangan: Pangkas daun terinfeksi, kontrol hama secara manual, dan aplikasikan fungisida.',
    'embunjelaga': 'Penanggulangan: Kendalikan serangga, bersihkan jelaga dari daun dengan air bersih.',
    'gall': 'Penanggulangan: Pangkas daun terinfeksi, kendalikan serangga dengan insektisida, dan jaga kebersihan kebun.',
    'layu': 'Penanggulangan: Buang tanaman terinfeksi, perbaiki drainase, dan aplikasikan fungisida.',
    'mosaic': 'Penanggulangan: Cabut tanaman terinfeksi dan kendalikan vektor virus.',
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route("/about", methods=['GET'])
def about():
    return render_template('about.html')

@app.route("/videoprojectnew", methods=['GET'])
def videoprojectnew():
    return render_template('videoprojectnew.html')

@app.route("/contact", methods=['GET'])
def contact():
    return render_template('contact.html')

@app.route("/ui", methods=['GET'])
def ui():
    return render_template('ui.html')

@app.route("/webcam", methods=['GET', 'POST'])
def webcam():
    session.clear()
    return render_template('ui.html')

@app.route("/detail_antraknosa", methods=['GET'])
def detail_antraknosa():
    return render_template('detail_antraknosa.html')

@app.route("/detail_berlubang", methods=['GET'])
def detail_berlubang():
    return render_template('detail_berlubang.html')

@app.route("/detail_gall", methods=['GET'])
def detail_gall():
    return render_template('detail_gall.html')

@app.route("/detail_embun", methods=['GET'])
def detail_embun():
    return render_template('detail_embun.html')

@app.route("/detail_layu", methods=['GET'])
def detail_layu():
    return render_template('detail_layu.html')

@app.route("/mosaic", methods=['GET'])
def mosaic():
    return render_template('mosaic.html')

@app.route('/video')
def video():
    return Response(generate_frames(path_x=session.get('video_path', None)), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/webapp')
def webapp():
    return Response(generate_frames(path_x=0), mimetype='multipart/x-mixed-replace; boundary=frame')

def webcam():
    session.clear()
    return render_template('ui.html')


@app.route('/FrontPage', methods=['GET','POST'])
def front():
    # Upload File Form: Create an instance for the Upload File Form
    form = UploadFileForm()
    print(form)
    if form.validate_on_submit():
        # Our uploaded video file path is saved here
        file = form.file.data
        file.save(os.path.join(os.path.abspath(os.path.dirname(__file__)), app.config['UPLOAD_FOLDER'],
                               secure_filename(file.filename)))  # Then save the file
        # Use session storage to save video file path
        session['video_path'] = os.path.join(os.path.abspath(os.path.dirname(__file__)), app.config['UPLOAD_FOLDER'],
                                             secure_filename(file.filename))
        pass
    return render_template('videoprojectnew.html', form=form)


def video_detection(path_x):
    video_capture = path_x
    cap = cv2.VideoCapture(1)
    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))

    model = YOLO("daun.pt")
    classNames = ['antraknosa', 'berlubang', 'embunjelaga', 'gall', 'layu', 'mosaic', 'normal']

    detected_diseases = []

    # Warna untuk setiap kelas penyakit
    colors = {
        'antraknosa': (255, 0, 0),    # Merah
        'berlubang': (0, 255, 0),     # Hijau
        'embunjelaga': (0, 0, 255),   # Biru
        'gall': (255, 255, 0),        # Kuning
        'layu': (255, 0, 255),        # Magenta
        'mosaic': (0, 255, 255),      # Cyan
        'normal': (0, 0, 0)           # Hitam
    }

    while True:
        success, img = cap.read()
        results = model(img, stream=True)
        detected_boxes = {}
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                conf = math.ceil((box.conf[0] * 100)) / 100
                cls = int(box.cls[0])
                class_name = classNames[cls]
                label = f'{class_name} {conf}'
                t_size = cv2.getTextSize(label, 0, fontScale=1, thickness=2)[0]
                c2 = x1 + t_size[0], y1 - t_size[1] - 3
                color = colors.get(class_name, (0, 0, 0))

                if conf > 0.5:
                    # Periksa apakah kelas penyakit ini sudah dideteksi
                    if class_name not in detected_boxes or detected_boxes[class_name][0] < conf:
                        detected_boxes[class_name] = (conf, (x1, y1, x2, y2), label, c2, color)

        # Gambarkan kotak-kotak deteksi tanpa tumpang tindih
        for class_name, (conf, (x1, y1, x2, y2), label, c2, color) in detected_boxes.items():
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            cv2.rectangle(img, (x1, y1), c2, color, -1, cv2.LINE_AA)
            cv2.putText(img, label, (x1, y1 - 2), 0, 1, [255, 255, 255], thickness=1, lineType=cv2.LINE_AA)
            detected_diseases.append(class_name)

            # Tambahkan rekomendasi penanggulangan ke frame
            recommendation = RECOMMENDATIONS.get(class_name, 'Tanaman Sehat, Tidak Diperlukan Penanggulangan')

            # Pecah rekomendasi menjadi beberapa baris jika terlalu panjang
            wrapped_text = text_wrap(recommendation, width=50)

            # Atur posisi teks rekomendasi di frame kamera
            y_offset = y2 + 20
            for i, line in enumerate(wrapped_text):
                y = y_offset + i * 20  # Spasi antar baris
                # Pastikan teks tidak melebihi tinggi frame
                if y + 20 < frame_height:
                    cv2.putText(img, line, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
                else:
                    break

        yield img, detected_diseases

def text_wrap(text, width):
    import textwrap
    wrapper = textwrap.TextWrapper(width=width)
    wrapped_text = wrapper.wrap(text=text)
    return wrapped_text
# Kelas untuk form upload file
class UploadFileForm(FlaskForm):
    file = FileField("File", validators=[InputRequired()])
    submit = SubmitField("Run")

def generate_frames(path_x=''):
    yolo_output = video_detection(path_x)
    for detection_, detected_diseases in yolo_output:
        ref, buffer = cv2.imencode('.jpg', detection_)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


def generate_frames_web(path_x):
    yolo_output = video_detection(path_x)
    for detection_, detected_diseases in yolo_output:
        ref, buffer = cv2.imencode('.jpg', detection_)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


def predict(opt):
    results = model(**vars(opt), stream=True)

    for result in results:
        if opt.save_txt:
            result_json = json.loads(result.tojson())
            yield json.dumps({'results': result_json})
        else:
            im0 = cv2.imencode('.jpg', result.plot())[1].tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + im0 + b'\r\n')

@app.route('/predict', methods=['GET', 'POST'])
def video_feed():
    if request.method == 'POST':
        uploaded_file = request.files.get('myfile')
        save_txt = request.form.get('save_txt', 'F')

        if uploaded_file:
            source = Path(__file__).parent / raw_data / uploaded_file.filename
            uploaded_file.save(source)
            opt.source = source
        else:
            opt.source, _ = update_options(request)

        opt.save_txt = True if save_txt == 'T' else False

    elif request.method == 'GET':
        opt.source, opt.save_txt = update_options(request)

    return Response(predict(opt), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default=ROOT / 'daun.pt', help='model path or triton URL')
    parser.add_argument('--source', type=str, default=ROOT / 'data/images', help='source directory for images or videos')
    parser.add_argument('--conf', '--conf-thres', type=float, default=0.25, help='object confidence threshold for detection')
    parser.add_argument('--iou', '--iou-thres', type=float, default=0.7, help='intersection over union (IoU) threshold for NMS')
    parser.add_argument('--imgsz', '--img', '--img-size', nargs='+', type=int, default=[640], help='image size as scalar or (h, w) list, i.e. (640, 480)')
    parser.add_argument('--half', action='store_true', help='use half precision (FP16)')
    parser.add_argument('--device', default='', help='device to run on, i.e. cuda device=0/1/2/3 or device=cpu')
    parser.add_argument('--show', '--view-img', default=False, action='store_true', help='show results if possible')
    parser.add_argument('--save', action='store_true', help='save images with results')
    parser.add_argument('--save_txt', '--save-txt', action='store_true', help='save results as .txt file')
    parser.add_argument('--save_conf', '--save-conf', action='store_true', help='save results with confidence scores')
    parser.add_argument('--save_crop', '--save-crop', action='store_true', help='save cropped images with results')
    parser.add_argument('--show_labels', '--show-labels', default=True, action='store_true', help='show labels')
    parser.add_argument('--show_conf', '--show-conf', default=True, action='store_true', help='show confidence scores')
    parser.add_argument('--max_det', '--max-det', type=int, default=300, help='maximum number of detections per image')
    parser.add_argument('--vid_stride', '--vid-stride', type=int, default=1, help='video frame-rate stride')
    parser.add_argument('--stream_buffer', '--stream-buffer', default=False, action='store_true', help='buffer all streaming frames (True) or return the most recent frame (False)')
    parser.add_argument('--line_width', '--line-thickness', default=None, type=int, help='The line width of the bounding boxes. If None, it is scaled to the image size.')
    parser.add_argument('--visualize', default=False, action='store_true', help='visualize model features')
    parser.add_argument('--augment', default=False, action='store_true', help='apply image augmentation to prediction sources')
    parser.add_argument('--agnostic_nms', '--agnostic-nms', default=False, action='store_true', help='class-agnostic NMS')
    parser.add_argument('--retina_masks', '--retina-masks', default=False, action='store_true', help='whether to plot masks in native resolution')
    parser.add_argument('--classes', type=list, help='filter results by class, i.e. classes=0, or classes=[0,2,3]')
    parser.add_argument('--boxes', default=True, action='store_false', help='Show boxes in segmentation predictions')
    parser.add_argument('--exist_ok', '--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    parser.add_argument('--project', default=ROOT / 'runs/detect', help='save results to project/name')
    parser.add_argument('--name', default='exp', help='save results to project/name')
    parser.add_argument('--dnn', action='store_true', help='use OpenCV DNN for ONNX inference')
    parser.add_argument('--raw_data', '--raw-data', default=ROOT / 'data/raw', help='save raw images to data/raw')
    parser.add_argument('--port', default=5000, type=int, help='port deployment')
    parser.add_argument('--model', type=str, default='best.pt')
    opt, unknown = parser.parse_known_args()

    print_args(vars(opt))

    port = opt.port
    delattr(opt, 'port')

    raw_data = Path(opt.raw_data)
    raw_data.mkdir(parents=True, exist_ok=True)
    delattr(opt, 'raw_data')

    model = YOLO(str(opt.model))

    app.run(host='0.0.0.0', port=port, debug=False)
    app.run(debug=True)
