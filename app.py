import re
from flask import Flask, render_template, request, jsonify
from transformers import DonutProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch

app = Flask(__name__)

# Load models and processors
# Using a cache directory to store the models
cache_dir = "./donut_models"

# Model for document classification
clf_processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-rvlcdip", cache_dir=cache_dir)
clf_model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-rvlcdip", cache_dir=cache_dir)

# Model for document parsing
parse_processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2", cache_dir=cache_dir)
parse_model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2", cache_dir=cache_dir)

device = "cuda" if torch.cuda.is_available() else "cpu"
clf_model.to(device)
parse_model.to(device)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    if file:
        image = Image.open(file.stream).convert("RGB")

        # --- Document Classification ---
        # prepare decoder inputs
        task_prompt = "<s_rvlcdip>"
        decoder_input_ids = clf_processor.tokenizer(task_prompt, add_special_tokens=False, return_tensors="pt").input_ids
        pixel_values = clf_processor(image, return_tensors="pt").pixel_values

        outputs = clf_model.generate(
            pixel_values.to(device),
            decoder_input_ids=decoder_input_ids.to(device),
            max_length=clf_model.decoder.config.max_position_embeddings,
            pad_token_id=clf_processor.tokenizer.pad_token_id,
            eos_token_id=clf_processor.tokenizer.eos_token_id,
            use_cache=True,
            bad_words_ids=[[clf_processor.tokenizer.unk_token_id]],
            return_dict_in_generate=True,
        )

        sequence = clf_processor.batch_decode(outputs.sequences)[0]
        sequence = sequence.replace(clf_processor.tokenizer.eos_token, "").replace(clf_processor.tokenizer.pad_token, "")
        sequence = re.sub(r"<.*?>", "", sequence, count=1).strip()
        doc_type = clf_processor.token2json(sequence)


        # --- Document Parsing ---
        task_prompt = "<s_cord-v2>"
        decoder_input_ids = parse_processor.tokenizer(task_prompt, add_special_tokens=False, return_tensors="pt").input_ids
        pixel_values = parse_processor(image, return_tensors="pt").pixel_values

        outputs = parse_model.generate(
            pixel_values.to(device),
            decoder_input_ids=decoder_input_ids.to(device),
            max_length=parse_model.decoder.config.max_position_embeddings,
            pad_token_id=parse_processor.tokenizer.pad_token_id,
            eos_token_id=parse_processor.tokenizer.eos_token_id,
            use_cache=True,
            bad_words_ids=[[parse_processor.tokenizer.unk_token_id]],
            return_dict_in_generate=True,
        )

        sequence = parse_processor.batch_decode(outputs.sequences)[0]
        sequence = sequence.replace(parse_processor.tokenizer.eos_token, "").replace(parse_processor.tokenizer.pad_token, "")
        sequence = re.sub(r"<.*?>", "", sequence, count=1).strip()
        doc_description = parse_processor.token2json(sequence)


        return jsonify({
            'document_type': doc_type,
            'description': doc_description
        })

if __name__ == '__main__':
    app.run(debug=True)
