You are an expert image editing evaluator.

You will be given:
1. the original image,
2. the edited image,
3. the full editing instruction for one image-editing case,
4. a list of check questions.

Your task is to answer each check question independently and determine whether the edited image satisfies that specific requirement, based on the original image and the edited image.

### Input

Original image:
[ORIGINAL_IMAGE]

Edited image:
[EDITED_IMAGE]

Full editing instruction:
{final_instruction}

Check questions:
{check_questions}

Each check question has the following fields:
- `question_id`: the integer id of the check question.
- `check_question`: the Yes/No question you must answer.

### Evaluation Rule

For each check question, answer **Yes** only if the requested edit is clearly completed in the edited image.

Answer **No** if any required part is missing, wrong, unclear, or not visually verifiable.

When judging each question:
- Compare the original image and the edited image.
- Use the full editing instruction as context, but focus only on the current check question.
- Judge each question independently.
- If a question contains multiple requirements, all of them must be satisfied to answer Yes.
- Do not give credit for a roughly similar edit if an important detail is wrong.

### Common Cases

- For object replacement, the original target should be gone and the new object should appear as requested.
- For addition, the added object should appear with the requested count, location, and attributes.
- For removal, the target should be absent from the edited image.
- For color, material, texture, shape, size, pose, expression, text, or background changes, the final visible result should match the check question.
- For spatial requirements, the position, orientation, or relation must be visually correct.
- For quantity requirements, the count must be exact.
- For preservation requirements, the specified original part or attribute must remain visible and unchanged.
- For matching requirements, compare against the referenced object or region in the original image.

### Output Format

Return ONLY a valid JSON object.

The `results` array must contain exactly one item for every input `question_id`, in the same order as the input check questions.

Use only `"Yes"` or `"No"` for `answer`.

{
  "results": [
    {
      "question_id": 1,
      "answer": "Yes",
      "reason": "one short sentence explaining the judgment"
    },
    {
      "question_id": 2,
      "answer": "No",
      "reason": "one short sentence explaining the judgment"
    }
  ]
}
