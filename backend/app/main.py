from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch
import json
import re

# ── Load model ────────────────────────────────────────────
MODEL_PATH = Path(r'G:\multi_domain_ner\models\clinical_ner_multi')
tokenizer  = AutoTokenizer.from_pretrained(str(MODEL_PATH))
model      = AutoModelForTokenClassification.from_pretrained(str(MODEL_PATH))
model.eval()

with open(MODEL_PATH / 'label_map.json') as f:
    label_data = json.load(f)
ID2LABEL = {int(k): v for k, v in label_data['id2label'].items()}

# ── Abbreviation expander ─────────────────────────────────
ABBREVS = [
    (r'\bNKDA\b','no known drug allergies'),
    (r'\bNKA\b','no known allergies'),
    (r'\bCOPD\b','chronic obstructive pulmonary disease'),
    (r'\bAFib\b','atrial fibrillation'),
    (r'\bDM2\b','type 2 diabetes mellitus'),
    (r'\bDM1\b','type 1 diabetes mellitus'),
    (r'\bHTN\b','hypertension'),
    (r'\bCAD\b','coronary artery disease'),
    (r'\bCHF\b','congestive heart failure'),
    (r'\bMI\b','myocardial infarction'),
    (r'\bTIA\b','transient ischemic attack'),
    (r'\bDVT\b','deep vein thrombosis'),
    (r'\bPE\b','pulmonary embolism'),
    (r'\bUTI\b','urinary tract infection'),
    (r'\bSOB\b','shortness of breath'),
    (r'\bCP\b','chest pain'),
    (r'\bCXR\b','chest X-ray'),
    (r'\bEKG\b','electrocardiogram'),
    (r'\bECG\b','electrocardiogram'),
    (r'\bBID\b','twice daily'),
    (r'\bTID\b','three times daily'),
    (r'\bPRN\b','as needed'),
    (r'\bpts\b','patients'),
    (r'\bpt\b','patient'),
    (r'\bc\/o\b','complains of'),
    (r'\bhx\b','history'),
    (r'\bs\/p\b','status post'),
    (r'\bR\/O\b','rule out'),
    (r'\br\/o\b','rule out'),
    (r'\bDx\b','diagnosis'),
    (r'\bTx\b','treatment'),
    (r'\bw\/\b','with'),
    (r'\bF\/U\b','follow up'),
    (r'\by\/o\b','year old'),
]
COMPILED = [(re.compile(p), r) for p, r in ABBREVS]

# ── Negation cues ─────────────────────────────────────────
NEGATION_CUES = [
    'no evidence of', 'no history of', 'no sign of',
    'ruled out', 'rules out', 'rule out',
    'denies', 'denied', 'without',
    'negative for', 'not present', 'absent',
    'no ', 'not ',
]

app = FastAPI(
    title='Multi-Domain NER API',
    version='3.0.0',
    description='Clinical NER — BioBERT | 5 entity types | Negation | Confidence'
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)


class ExtractionRequest(BaseModel):
    text            : str
    expand_abbrevs  : bool = True
    detect_negation : bool = True


class EntitySpan(BaseModel):
    text       : str
    label      : str
    start      : int
    end        : int
    negated    : bool  = False
    confidence : float = 0.0


class ExtractionResponse(BaseModel):
    text          : str
    expanded_text : str
    entities      : list[EntitySpan]
    entity_count  : int
    negated_count : int


def expand_abbreviations(text: str) -> str:
    for pattern, replacement in COMPILED:
        text = pattern.sub(replacement, text)
    return text


def is_negated(entity_start: int, full_text: str) -> bool:
    window = full_text[max(0, entity_start - 60):entity_start].lower()
    return any(cue in window for cue in NEGATION_CUES)


def extract_entities(text: str, detect_negation: bool) -> list[EntitySpan]:
    inputs = tokenizer(
        text,
        return_tensors='pt',
        truncation=True,
        max_length=512,
        return_offsets_mapping=True,
    )
    offset_mapping = inputs.pop('offset_mapping')[0].tolist()

    with torch.no_grad():
        outputs = model(**inputs)

    logits      = outputs.logits[0]
    probs       = torch.softmax(logits, dim=-1)
    pred_ids    = torch.argmax(probs, dim=-1).tolist()
    confidences = torch.max(probs, dim=-1).values.tolist()
    tokens      = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    # Build word-level predictions by collapsing subwords
    word_preds = []
    for token, pred_id, conf, offset in zip(tokens, pred_ids, confidences, offset_mapping):
        # Skip special tokens
        if offset[0] == 0 and offset[1] == 0:
            continue
        is_subword = token.startswith('##')
        if is_subword and word_preds:
            # Extend previous word
            word_preds[-1]['end']   = offset[1]
            word_preds[-1]['text']  = text[word_preds[-1]['start']:offset[1]]
        else:
            word_preds.append({
                'text'      : text[offset[0]:offset[1]],
                'label'     : ID2LABEL.get(pred_id, 'O'),
                'start'     : offset[0],
                'end'       : offset[1],
                'confidence': round(conf * 100, 1),
            })

    # Merge consecutive B-/I- into entity spans
    entities       = []
    current_entity = None

    for wp in word_preds:
        label = wp['label']

        if label.startswith('B-'):
            if current_entity:
                entities.append(current_entity)
            current_entity = {
                'text'       : wp['text'],
                'label'      : label[2:],
                'start'      : wp['start'],
                'end'        : wp['end'],
                'confidence' : wp['confidence'],
                'conf_sum'   : wp['confidence'],
                'conf_count' : 1,
            }

        elif label.startswith('I-') and current_entity:
            # Check space between tokens and include it
            current_entity['text']        = text[current_entity['start']:wp['end']]
            current_entity['end']         = wp['end']
            current_entity['conf_sum']   += wp['confidence']
            current_entity['conf_count'] += 1
            current_entity['confidence']  = round(
                current_entity['conf_sum'] / current_entity['conf_count'], 1
            )

        else:
            if current_entity:
                entities.append(current_entity)
                current_entity = None

    if current_entity:
        entities.append(current_entity)

    # Add negation + build response
    result = []
    for e in entities:
        result.append(EntitySpan(
            text       = e['text'],
            label      = e['label'],
            start      = e['start'],
            end        = e['end'],
            negated    = is_negated(e['start'], text) if detect_negation else False,
            confidence = e['confidence'],
        ))

    return result


@app.get('/health')
def health():
    return {
        'status'  : 'ok',
        'model'   : 'BioBERT multi-entity v3',
        'version' : '3.0.0',
        'entities': ['Disease', 'Drug', 'Symptom', 'Treatment', 'Body_Part'],
        'features': ['abbreviation_expansion', 'negation_detection', 'confidence_scores'],
    }


@app.post('/extract', response_model=ExtractionResponse)
def extract(request: ExtractionRequest):
    expanded = expand_abbreviations(request.text) if request.expand_abbrevs else request.text
    entities = extract_entities(expanded, request.detect_negation)
    return ExtractionResponse(
        text          = request.text,
        expanded_text = expanded,
        entities      = entities,
        entity_count  = len(entities),
        negated_count = sum(1 for e in entities if e.negated),
    )