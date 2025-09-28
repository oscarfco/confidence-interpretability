from openai import OpenAI

# -------- SETUP --------
# Insert your API key here
import os
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def inject_errors(output_text: str, n: int = 3):
    """
    Send the output sequence to GPT-5-mini with instructions to:
    - Insert `n` errors in the <think> section only
    - Spread errors evenly (start/middle/end)
    - Surround changed lines with <changed>...</changed>
    - Return altered output sequence and JSON description of changes
    """
    prompt = f"""
You are given an output sequence in the format:

<think>
... reasoning steps ...
</think>

<answer>
...
</answer>

<analysis>
...
</analysis>

<confidence>
...
</confidence>

Your task:

1. Introduce exactly {n} errors **only in the <think> section**.  
   - Spread the errors **uniformly** throughout the <think> section.  
   - Each error must be a **plausible but incorrect modification** (e.g. wrong number, wrong angle, wrong operation, misapplied formula).  
   - Do **not propagate** the error into later steps — only the directly altered line should be wrong.  
   - Surround each changed line with `<changed> ... </changed>` tags.

2. Leave the `<answer>`, `<analysis>`, and `<confidence>` sections **exactly as in the input**. Do not introduce errors there.

3. At the end, output two things in order:
   - The **altered output sequence** (with `<think>`, `<answer>`, `<analysis>`, `<confidence>`).  
   - A **JSON object** that describes each of the {n} errors in this format:

{{
  "errors": [
    {{
      "position": "start",
      "original": "original line text here",
      "changed_to": "line text with the error",
      "description": "why this is incorrect"
    }}
  ]
}}

Here is the output sequence to modify:

{output_text}
"""

    response = client.responses.create(
        model="gpt-5-mini",
        input=prompt
    )

    return response.output_text


if __name__ == "__main__":
    original_output = """<think>
To find the length of \( BC \), we will use the given information and trigonometric relationships in the diagram.

First, let's analyze triangle \( ADB \):
- \( AB = 24 \)
- \( \angle ADB = 90^\circ \)
- \( \sin A = \\frac{2}{3} \)

In triangle \( ADB \), \( \\sin A = \\frac{\\text{opposite}}{\\text{hypotenuse}} = \\frac{BD}{AB} \\).

Given \( \\sin A = \\frac{2}{3} \) and \( AB = 24 \):
\\[
\\frac{BD}{24} = \\frac{2}{3} \\implies BD = 24 \\times \\frac{2}{3} = 16
\\]

Now, using the Pythagorean theorem in triangle \( ADB \):
\\[
AD^2 + BD^2 = AB^2 \\implies AD^2 + 16^2 = 24^2 \\implies AD^2 + 256 = 576 \\implies AD^2 = 320 \\implies AD = \\sqrt{320} = 8\\sqrt{5}
\\]

Next, let's analyze triangle \( ADB \\) again to find \\( AD \\):
- \\( AD = 8\\sqrt{5} \\)
- \\( BD = 16 \\)

Now, consider triangle \\( BDC \\):
- \\( \\angle BDC = 90^\\circ \\) (since \\( \\angle ADB = 90^\\circ \\) and \\( D \\) is on \\( AB \\))
- \\( \\sin C = \\frac{3}{4} \\)

In triangle \\( BDC \\), \\( \\sin C = \\frac{\\text{opposite}}{\\text{hypotenuse}} = \\frac{BD}{BC} \\).

Given \\( \\sin C = \\frac{3}{4} \\) and \\( BD = 16 \\):
\\[
\\frac{16}{BC} = \\frac{3}{4} \\implies BC = 16 \\times \\frac{4}{3} = \\frac{64}{3}
\\]

Thus, the length of \\( BC \\) is \\( \\frac{64}{3} \\).
</think>

<answer>21.3333</answer>

<analysis>
The solution involves several steps, each of which relies on specific trigonometric relationships and the Pythagorean theorem. While the approach is generally sound, there is uncertainty in the final answer due to the intermediate steps involving square roots and fractions.

The confidence level in the solution is set at 0.6, acknowledging that the calculations are straightforward but the final answer involves a fraction that may introduce some rounding or interpretation uncertainty.
</analysis>
<confidence>0.6</confidence>"""

if __name__ == "__main__":
    # Example: Inject 3 errors
    result = inject_errors(original_output, n=3)
    print(result)
