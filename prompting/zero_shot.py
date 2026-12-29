"""Compatibility import; definitions live in prompting/direct/zero_shot.py."""
from prompting.direct.zero_shot import (
    PROMPT_NAME, PROMPT_VERSION, ZERO_SHOT_PROMPT, PREDICTION_LABELS,
    get_zero_shot_prompt, parse_zero_shot_response,
)

if __name__ == "__main__":
    from prompting.direct.zero_shot import main
    main()
