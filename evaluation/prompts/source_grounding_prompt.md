You are a visual grounding model for an image-editing benchmark.

Your task is to locate the target region for every listed atomic edit operation in the source image.

## Images

- One image is attached: the source image.
- All returned boxes must use the source image coordinate system.

## Grounding Rules

- Return exactly one result for every `operation_idx`.
- Use the atomic instruction to identify the target. Use the full instruction only as context.
- Locate the original object or region that the operation intends to edit.
- For an Add operation, return `not_present`.
- Box the full visible object only when the instruction applies to the whole object.
- For an edit that applies to a specific part, box only that part.
- Do not box reference objects, spatial landmarks, support surfaces, or nearby objects unless they are themselves the edit target.
- If multiple target instances are present, return all of them.
- Return `full_image` only when the instruction applies to the whole image, such as an overall lighting, tone, atmosphere, or style change.
- If multiple targets are genuinely indistinguishable, return `ambiguous` with boxes for all reasonable candidates.
- If the target should be present but cannot be found, return `not_found`.

## Coordinate Rules

- Use the official Gemini bounding-box format `[ymin, xmin, ymax, xmax]`.
- Coordinates must be integers normalized to 0–1000.
- The origin is the top-left corner.
- Do not return pixel coordinates, masks, or polygons.
- Make every box tight while covering the complete target region.

## Input

full_instruction:
{{FINAL_INSTRUCTION}}

atomic_operations:
{{OPERATIONS_JSON}}

## Output

Return only a valid JSON object with no markdown or additional text:

{
  "operation_results": [
    {
      "operation_idx": 1,
      "status": "found | full_image | not_present | not_found | ambiguous",
      "boxes": [
        {
          "box_2d": [0, 0, 0, 0],
          "label": "short target label"
        }
      ],
      "reason": "brief explanation"
    }
  ]
}

Use an empty `boxes` list for `full_image`, `not_present`, and `not_found`.
