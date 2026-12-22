from pathlib import Path
import json,csv
p=Path(__file__).resolve().parent
items=json.loads((p/"sample_unlabeled.json").read_text())

positive={
11:([0],"Explicit exclusion of responsibility for display/misuse."),
28:([0],"Express disclaimer of guarantees about output."),
30:([2],"Provider may change preview without notice."),
31:([0],"Transfers preview-use risk to the user."),
45:([1],"Provider may suspend or terminate access without cause/notice."),
46:([1],"Provider reserves unrestricted refusal of service."),
51:([0],"Explicit blanket warranty disclaimer."),
52:([0],"Explicit exclusion of multiple warranties."),
53:([0],"Explicit disclaimer of service guarantees."),
54:([0],"Assigns full responsibility and risk of loss to user."),
55:([0],"Explicit exclusion of provider liability; introductory sentence."),
60:([0],"Express limitation of liability even if notified."),
61:([0],"Excludes liability for failures beyond provider control."),
62:([2],"Express provider right to amend terms at its discretion."),
64:([4],"Continued service use treated as agreement to revisions."),
65:([4],"Continued website use treated as agreement to revisions."),
67:([6],"Exclusive jurisdiction and venue specified."),
74:([2],"Provider can post revised version to amend agreement.")
}
excluded={20,21,22,56,57,58,59}
notes={8:"Termination follows stated under-age eligibility rule, not unrestricted discretion.",
12:"Removal is limited to content violating applicable law or policies; not coded as unqualified discretionary removal.",
17:"Moral-rights waiver is outside the eight categories.",
27:"Accuracy warning alone, without an explicit waiver of responsibility.",
29:"User duty alone is not a provider liability exclusion.",
36:"Change follows a user-selected downgrade.",
41:"Deletion follows account cancellation/termination, not an unconditional removal right.",
47:"Mentions existing limitations without independently imposing one.",
63:"Notice obligation rather than an unconstrained unilateral-change right.",
68:"Exception allowing injunctive relief, not an exclusive forum requirement."}
with (p/"github_pilot_annotations.csv").open("w",encoding="utf-8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["id","section","sentence","labels","review_status","rationale"]);w.writeheader()
    for x in items:
        i=x["id"]
        if i in excluded:row={"labels":"","review_status":"excluded","rationale":"Incomplete list item; not a complete standalone clause."}
        elif i in positive:
            labs,why=positive[i];row={"labels":";".join(map(str,labs)),"review_status":"AI-assisted draft","rationale":why}
        else:row={"labels":"","review_status":"AI-assisted draft","rationale":notes.get(i,"No explicit trigger for the eight operational categories.")}
        w.writerow({**x,**row})
print("Annotated",len(items)-len(excluded),"complete sampled passages; excluded",len(excluded),"list fragments.")
