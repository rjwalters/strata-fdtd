# Calibration trims Unicode whitespace around lines, but its value parser
# consumes only ASCII spaces and tabs between the colon and the score.
def number: "[+]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?";
def clears_threshold:
  capture("\\A[ \\t]*(?<score>\(number))\\s+\\(threshold\\s+(?<threshold>\(number))\\)\\z")
  # Use floating-point values, as self_release_clears and calibration do.
  | (.score | tonumber + 0) as $score
  | (.threshold | tonumber + 0) as $threshold
  | 0 < $threshold and $threshold < 1 and $threshold <= $score and $score <= 1;

# parse_confidence prefers the first canonical Markdown bullet. Its soft-wrap
# handling can join a lone dash to a label on the next line. Recognize that
# candidate too, but require a definite single-line list item for a new record.
def first_confidence:
  join("\n")
  | capture("(?:\\A|\\n)-(?<gap>[^\\S\\n]*|\\n)\\*\\*Confidence\\*\\*:(?<value>[^\\n]*)")
  | select(.gap | test("\\A[ \\t]+\\z"))
  | .value;

def release_record:
  split("\n") | map(gsub("\\A\\s+|\\s+\\z"; ""))
  | {marker: any(.[]; . == "<!-- champion:merge-risk-self-release -->"),
     confidence: (first_confidence // "")};

def complete: .marker and ((.confidence | clears_threshold) // false);

def can_post($self_release; $block):
  release_record
  | if $self_release == "true" then
      ($block | release_record) as $current
      | ($current | complete) and .marker and (.confidence == $current.confidence)
    else
      .marker | not
    end;
