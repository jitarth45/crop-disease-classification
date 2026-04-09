def format_answer(plant_name: str, plant_data: dict, confidence: float) -> str:
    if not plant_data:
        return "No data found for this leaf."

    scientific_name = plant_data.get("scientific_name", "Unknown")
    benefits = plant_data.get("benefits", [])
    disadvantages = plant_data.get("disadvantages", [])
    nutritional_value = plant_data.get("nutritional_value", [])
    uses = plant_data.get("uses", [])

    answer = []
    answer.append(f"## Predicted Leaf: {plant_name}")
    answer.append(f"**Scientific Name:** {scientific_name}")
    answer.append(f"**Model Confidence:** {confidence:.2%}")

    if benefits:
        answer.append("\n### Benefits")
        for item in benefits:
            answer.append(f"- {item}")

    if disadvantages:
        answer.append("\n### Disadvantages")
        for item in disadvantages:
            answer.append(f"- {item}")

    if nutritional_value:
        answer.append("\n### Nutritional Value")
        for item in nutritional_value:
            answer.append(f"- {item}")

    if uses:
        answer.append("\n### Uses")
        for item in uses:
            answer.append(f"- {item}")

    answer.append(
        "\n### Note\n"
        "This response is generated from your local trained classifier and JSONL knowledge base."
    )
    return "\n".join(answer)