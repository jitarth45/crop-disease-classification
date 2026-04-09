#imports
import json
import torch
from PIL import Image
from torchvision import transforms, models

from config import MODEL_PATH, CLASS_NAMES_PATH, IMAGE_SIZE, CONFIDENCE_THRESHOLD


class LeafVisionClassifier:
    def __init__(self):
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            self.class_names = json.load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
        ])

        self.model = models.resnet18(weights=None)
        in_features = self.model.fc.in_features
        self.model.fc = torch.nn.Linear(in_features, len(self.class_names))
        self.model.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def predict(self, image: Image.Image) -> dict:
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            probs = torch.softmax(outputs, dim=1)
            score, pred_idx = torch.max(probs, dim=1)

        score = float(score.item())
        pred_idx = int(pred_idx.item())
        tree_name = self.class_names[pred_idx].title()

        supported = score >= CONFIDENCE_THRESHOLD

        all_scores = []
        for idx, class_name in enumerate(self.class_names):
            all_scores.append({
                "label": class_name.title(),
                "score": float(probs[0][idx].item())
            })

        all_scores = sorted(all_scores, key=lambda x: x["score"], reverse=True)

        return {
            "raw_label": self.class_names[pred_idx],
            "tree_name": tree_name,
            "score": score,
            "supported": supported,
            "all_scores": all_scores
        }