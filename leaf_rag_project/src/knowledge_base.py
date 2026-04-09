import json
import os
from typing import List, Dict


class PlantKnowledgeBase:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.documents: List[Dict] = []
        self.plant_lookup = {}

    def load_jsonl(self) -> list:
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Knowledge file not found: {self.data_path}")

        data = []
        with open(self.data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data

    def build_documents(self) -> None:
        data = self.load_jsonl()
        self.documents = data

        plant_lookup = {}
        for plant in data:
            plant_lookup[plant["tree_name"].lower()] = plant

        self.plant_lookup = plant_lookup

    def ensure_ready(self) -> None:
        if not self.documents:
            self.build_documents()

    def get_plant_metadata(self, tree_name: str) -> dict:
        return self.plant_lookup.get(tree_name.lower(), {})

    def search(self, query: str, tree_name: str) -> Dict:
        return self.get_plant_metadata(tree_name)