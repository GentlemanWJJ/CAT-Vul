CWE_MAP = {
    "CWE-77": [0, "Improper Neutralization of Special Elements used in a Command ('Command Injection')", "class"],
    "CWE-20": [1, "Improper Input Validation", "pillar"],
    "CWE-682": [2, "Incorrect Calculation", "pillar"],
    "CWE-78": [3, "Improper Neutralization of Special Elements used in an OS Command ('OS Command Injection')", "base"],
    "CWE-362": [4, "Concurrent Execution using Shared Resource with Improper Synchronization ('Race Condition')", "class"],
    "CWE-754": [5, "Improper Check for Unusual or Exceptional Conditions", "class"],
    "CWE-476": [6, "NULL Pointer Dereference", "base"],
    "CWE-287": [7, "Improper Authentication", "class"],
    "CWE-269": [8, "Improper Privilege Management", "class"],
    "CWE-59": [9, "Improper Link Resolution Before File Access ('Link Following')", "base"],
    "CWE-18": [10, "Improper Sanitization of Filename", "category"],
    "CWE-264": [11, "Improper Access Control", "category"],
    "CWE-416": [12, "Use After Free", "variant"],
    "CWE-79": [13, "Improper Neutralization of Input During Web Page Generation ('Cross-site Scripting')", "base"],
    "CWE-617": [14, "Reachable Assertion", "base"],
    "CWE-399": [15, "Resource Exhaustion", "deprecated"],
    "CWE-125": [16, "Out-of-bounds Read", "base"],
    "CWE-22": [17, "Improper Limitation of a Pathname to a Restricted Directory ('Path Traversal')", "base"],
    "CWE-285": [18, "Improper Authorization", "class"],
    "CWE-404": [19, "Improper Resource Shutdown or Release", "class"],
    "CWE-189": [20, "Numeric Errors", "category"],
    "CWE-369": [21, "Divide By Zero", "base"],
    "CWE-674": [22, "Uncontrolled Recursion", "class"],
    "CWE-190": [23, "Integer Overflow or Wraparound", "base"],
    "CWE-415": [24, "Double Free", "variant"],
    "CWE-835": [25, "Infinite Loop", "base"],
    "CWE-17": [26, "Improper Handling of Multiple Inputs to a Function", "category"],
    "CWE-134": [27, "Use of Externally-Controlled Format String", "base"],
    "CWE-19": [28, "Improper Input Handling", "category"],
    "CWE-254": [29, "Security Features Bypass", "category"],
    "CWE-704": [30, "Incorrect Type Conversion or Cast", "class"],
    "CWE-732": [31, "Incorrect Permission Assignment for Critical Resource", "base"],
    "CWE-400": [32, "Uncontrolled Resource Consumption ('Resource Exhaustion')", "base"],
    "CWE-311": [33, "Missing Encryption of Sensitive Data", "base"],
    "CWE-94": [34, "Improper Control of Generation of Code ('Code Injection')", "base"],
    "CWE-200": [35, "Exposure of Sensitive Information to an Unauthorized Actor", "base"],
    "CWE-388": [36, "Improper Handling of Exceptional Conditions", "deprecated"],
    "CWE-772": [37, "Missing Release of Resource after Effective Lifetime", "variant"],
    "CWE-834": [38, "Excessive Iteration", "variant"],
    "CWE-119": [39, "Improper Restriction of Operations within the Bounds of a Memory Buffer", "class"],
    "CWE-787": [40, "Out-of-bounds Write", "base"],
    "CWE-284": [41, "Improper Access Control", "deprecated"],
    "CWE-310": [42, "Cryptographic Issues", "category"],
    "CWE-358": [43, "Improperly Implemented Security Check for Certificate Validity or Revocation", "variant"],
}

def get_cwe_description(cwe_id: str) -> str:
    if cwe_id in CWE_MAP:
        return CWE_MAP[cwe_id][1]
    return "Unknown CWE type"

def get_cwe_id(cwe_id: str) -> int:
    if cwe_id in CWE_MAP:
        return CWE_MAP[cwe_id][0]
    return -1
