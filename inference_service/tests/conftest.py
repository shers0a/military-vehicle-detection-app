from app.config import Settings

# Tests check the defaults in the code, not whatever a developer has in a local .env file.
Settings.model_config["env_file"] = None
