import json,sys
request=json.load(sys.stdin)
print(json.dumps({"ok":True,"output":{"echo":request["input"]}}))
