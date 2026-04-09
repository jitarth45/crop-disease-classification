from src.prompts import format_answer


class LeafRAGEngine:
    def __init__(self, kb, vision_model):
        self.kb = kb
        self.vision_model = vision_model

    def answer_from_image(self, image, user_question: str = "") -> dict:
        prediction = self.vision_model.predict(image)

        if not prediction["supported"]:
            return {
                "success": False,
                "message": "Model is not confident enough. Please upload a clearer leaf image.",
                "prediction": prediction,
                "answer": None,
                "retrieved_chunks": []
            }

        tree_name = prediction["tree_name"]
        confidence = prediction["score"]

        plant_data = self.kb.search(user_question, tree_name)
        answer = format_answer(tree_name, plant_data, confidence)

        return {
            "success": True,
            "message": "Answer generated successfully.",
            "prediction": prediction,
            "answer": answer,
            "retrieved_chunks": plant_data
        }