import requests
import json

url = "https://api.twitterapi.io/twitter/tweets"

headers = {
  "X-API-Key": "new1_9acddc71c1014dc9ae0e664447cfe8b6",
}

params = {
  "tweet_ids": '2009247314695618758,2009378212594503817,2009313997183439238,2009477519951688127,2009183301446373427,2009157111201346027,2009296360525169150,2009208915209109743,2009302787557929337,2009233630439121069'
}

response = requests.get(
  url,
  headers=headers,
  params=params
)

lib = json.loads(response.text)
with open("response.json", "w") as f:
  json.dump(lib, f, indent=2)