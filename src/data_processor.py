"""
Data processing classes for different dataset types
"""

import json
import torch
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Union
from pathlib import Path
from datasets import Dataset, load_dataset, DatasetDict
from transformers import PreTrainedTokenizer
import logging
import os


class BaseDataProcessor(ABC):
    """Base class for data processing"""
    
    def __init__(self, tokenizer: PreTrainedTokenizer, data_path: str, max_length: int = 2048, **kwargs):
        self.tokenizer = tokenizer
        self.data_path = data_path
        self.max_length = max_length
        self.logger = logging.getLogger(__name__)
        
        # Additional parameters for different data sources
        self.dataset_config = kwargs.get('dataset_config', None)
        self.cache_dir = kwargs.get('cache_dir', None)
        # Support both old and new token parameter names for backwards compatibility
        self.token = kwargs.get('token', kwargs.get('use_auth_token', None))
        
        # Ensure tokenizer has pad token
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    @abstractmethod
    def load_raw_data(self) -> Union[Dict[str, Any], DatasetDict]:
        """Load raw data from file or HuggingFace dataset"""
        pass
    
    @abstractmethod
    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        """Format a single example into instruction-input-output format"""
        pass
    
    def is_huggingface_dataset(self) -> bool:
        """Check if data_path is a HuggingFace dataset name"""
        # If data_path doesn't exist as a file and doesn't contain common file extensions
        if not os.path.exists(self.data_path) and not any(
            self.data_path.endswith(ext) for ext in ['.json', '.jsonl', '.csv', '.tsv', '.txt', '.parquet']
        ):
            return True
        return False
    
    def load_huggingface_dataset(self) -> DatasetDict:
        """Load dataset from HuggingFace Hub"""
        try:
            self.logger.info(f"Loading HuggingFace dataset: {self.data_path}")
            dataset = load_dataset(
                self.data_path,
                self.dataset_config,
                cache_dir=self.cache_dir,
                token=self.token
            )
            self.logger.info(f"Successfully loaded dataset with splits: {list(dataset.keys())}")
            return dataset
        except Exception as e:
            self.logger.error(f"Failed to load HuggingFace dataset {self.data_path}: {str(e)}")
            raise
    
    def load_local_file(self) -> Dict[str, List[Dict]]:
        """Load dataset from local file"""
        try:
            self.logger.info(f"Loading local file: {self.data_path}")
            
            if self.data_path.endswith('.jsonl'):
                data = []
                with open(self.data_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            data.append(json.loads(line.strip()))
            elif self.data_path.endswith('.json'):
                with open(self.data_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            elif self.data_path.endswith(('.csv', '.tsv')):
                import pandas as pd
                separator = '\t' if self.data_path.endswith('.tsv') else ','
                df = pd.read_csv(self.data_path, sep=separator)
                data = df.to_dict('records')
            else:
                raise ValueError(f"Unsupported file format: {self.data_path}")
            
            # Convert to split format if it's a single list
            if isinstance(data, list):
                split_idx = int(0.9 * len(data))
                return {
                    'train': data[:split_idx],
                    'validation': data[split_idx:] if len(data) > 10 else data[:1]  # At least 1 sample for validation
                }
            else:
                return data
                
        except Exception as e:
            self.logger.error(f"Failed to load local file {self.data_path}: {str(e)}")
            raise
    
    def tokenize_function(self, examples):
        """Tokenize the formatted examples"""
        # Combine instruction and input if input exists
        prompts = []
        responses = []
        
        for i in range(len(examples['instruction'])):
            instruction = examples['instruction'][i]
            input_text = examples.get('input', [''] * len(examples['instruction']))[i]
            output = examples['output'][i]
            
            # Format prompt
            if input_text.strip():
                prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
            else:
                prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
            
            prompts.append(prompt)
            responses.append(output)
        
        # Tokenize prompts and responses
        model_inputs = self.tokenizer(
            prompts,
            truncation=True,
            max_length=self.max_length - 512,  # Reserve space for response
            padding=False,
            return_tensors=None
        )
        
        # Tokenize responses
        labels = self.tokenizer(
            responses,
            truncation=True,
            max_length=512,
            padding=False,
            return_tensors=None
        )
        
        # Combine inputs and labels
        input_ids = []
        attention_mask = []
        labels_final = []
        
        for i in range(len(model_inputs['input_ids'])):
            # Get prompt and response tokens
            prompt_ids = model_inputs['input_ids'][i]
            response_ids = labels['input_ids'][i]
            
            # Combine prompt and response
            combined_ids = prompt_ids + response_ids + [self.tokenizer.eos_token_id]
            
            # Truncate if too long
            if len(combined_ids) > self.max_length:
                combined_ids = combined_ids[:self.max_length]
            
            # Create attention mask
            attn_mask = [1] * len(combined_ids)
            
            # Create labels (mask prompt tokens)
            label_ids = [-100] * len(prompt_ids) + response_ids + [self.tokenizer.eos_token_id]
            if len(label_ids) > self.max_length:
                label_ids = label_ids[:self.max_length]
            
            input_ids.append(combined_ids)
            attention_mask.append(attn_mask)
            labels_final.append(label_ids)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels_final
        }
    
    def create_dataset(self, split: str) -> Dataset:
        """Create a dataset from the raw data"""
        raw_data = self.load_raw_data()
        
        # Handle both HuggingFace DatasetDict and local dict formats
        if isinstance(raw_data, DatasetDict):
            if split not in raw_data:
                available_splits = list(raw_data.keys())
                self.logger.warning(f"Split '{split}' not found. Available splits: {available_splits}")
                # Use the first available split as fallback
                if available_splits:
                    split = available_splits[0]
                    self.logger.info(f"Using fallback split: '{split}'")
                else:
                    raise ValueError("No splits available in the dataset")
            
            # Convert HuggingFace dataset to our format
            hf_dataset = raw_data[split]
            formatted_data = {
                'instruction': [],
                'input': [],
                'output': []
            }
            
            for example in hf_dataset:
                formatted = self.format_example(example)
                formatted_data['instruction'].append(formatted['instruction'])
                formatted_data['input'].append(formatted.get('input', ''))
                formatted_data['output'].append(formatted['output'])
                
        else:
            # Handle local file format
            if split not in raw_data:
                raise ValueError(f"Split '{split}' not found in data. Available splits: {list(raw_data.keys())}")
            
            # Format examples
            formatted_data = {
                'instruction': [],
                'input': [],
                'output': []
            }
            
            for example in raw_data[split]:
                formatted = self.format_example(example)
                formatted_data['instruction'].append(formatted['instruction'])
                formatted_data['input'].append(formatted.get('input', ''))
                formatted_data['output'].append(formatted['output'])
        
        # Create dataset
        dataset = Dataset.from_dict(formatted_data)
        
        # Tokenize
        tokenized_dataset = dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=dataset.column_names,
            desc=f"Tokenizing {split} split"
        )
        
        self.logger.info(f"Created {split} dataset with {len(tokenized_dataset)} examples")
        return tokenized_dataset
    
    def get_train_dataset(self, split: str = "train") -> Dataset:
        """Get training dataset"""
        return self.create_dataset(split)
    
    def get_eval_dataset(self, split: str = "validation") -> Dataset:
        """Get evaluation dataset"""
        return self.create_dataset(split)
    
    def load_and_process(self, max_samples: Optional[int] = None) -> Dataset:
        """Load and process data, returning a dataset
        
        Args:
            max_samples: Maximum number of samples to load (for testing)
        
        Returns:
            Dataset: Processed dataset ready for training
        """
        # Load the training dataset
        dataset = self.get_train_dataset()
        
        # Limit samples if specified (useful for testing)
        if max_samples is not None and len(dataset) > max_samples:
            dataset = dataset.select(range(max_samples))
            self.logger.info(f"Limited dataset to {max_samples} samples for testing")
        
        return dataset


class AlpacaDataProcessor(BaseDataProcessor):
    """Data processor for Alpaca-style datasets"""
    
    def load_raw_data(self) -> Union[Dict[str, Any], DatasetDict]:
        """Load Alpaca dataset from local file or HuggingFace"""
        if self.is_huggingface_dataset():
            return self.load_huggingface_dataset()
        else:
            return self.load_local_file()
    
    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        """Format Alpaca example"""
        return {
            'instruction': example.get('instruction', ''),
            'input': example.get('input', ''),
            'output': example.get('output', '')
        }


class ConversationDataProcessor(BaseDataProcessor):
    """Data processor for conversation datasets"""
    
    def load_raw_data(self) -> Union[Dict[str, Any], DatasetDict]:
        """Load conversation dataset from local file or HuggingFace"""
        if self.is_huggingface_dataset():
            return self.load_huggingface_dataset()
        else:
            return self.load_local_file()
    
    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        """Format conversation example"""
        conversations = example.get('conversations', [])
        
        if len(conversations) < 2:
            return {'instruction': '', 'input': '', 'output': ''}
        
        # Find the first human-assistant pair
        instruction = ""
        output = ""
        
        for conv in conversations:
            if conv.get('from') == 'human':
                instruction = conv.get('value', '')
            elif conv.get('from') == 'gpt' and instruction:
                output = conv.get('value', '')
                break
        
        return {
            'instruction': instruction,
            'input': '',
            'output': output
        }


class CustomDataProcessor(BaseDataProcessor):
    """Data processor for custom datasets"""
    
    def __init__(self, tokenizer: PreTrainedTokenizer, data_path: str, max_length: int = 2048,
                 instruction_key: str = "instruction", input_key: str = "input", output_key: str = "output", **kwargs):
        super().__init__(tokenizer, data_path, max_length, **kwargs)
        self.instruction_key = instruction_key
        self.input_key = input_key
        self.output_key = output_key
    
    def load_raw_data(self) -> Union[Dict[str, Any], DatasetDict]:
        """Load custom dataset from local file or HuggingFace"""
        if self.is_huggingface_dataset():
            return self.load_huggingface_dataset()
        else:
            return self.load_local_file()
    
    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        """Format custom example"""
        return {
            'instruction': example.get(self.instruction_key, ''),
            'input': example.get(self.input_key, ''),
            'output': example.get(self.output_key, '')
        }


class HuggingFaceDataProcessor(BaseDataProcessor):
    """Data processor for HuggingFace datasets"""
    
    def __init__(self, tokenizer: PreTrainedTokenizer, data_path: str, max_length: int = 2048, **kwargs):
        super().__init__(tokenizer, data_path, max_length, **kwargs)
    
    def load_raw_data(self) -> DatasetDict:
        """Load HuggingFace dataset"""
        return self.load_huggingface_dataset()
    
    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        """Format HuggingFace example (override in subclasses for specific datasets)"""
        # Default implementation - override for specific datasets
        return {
            'instruction': example.get('instruction', example.get('question', '')),
            'input': example.get('input', example.get('context', '')),
            'output': example.get('output', example.get('answer', ''))
        }


# Popular HuggingFace dataset processors
class AlpacaGPT4DataProcessor(HuggingFaceDataProcessor):
    """Processor for vicgalle/alpaca-gpt4 dataset"""
    
    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        return {
            'instruction': example.get('instruction', ''),
            'input': example.get('input', ''),
            'output': example.get('output', '')
        }


class DollyDataProcessor(HuggingFaceDataProcessor):
    """Processor for databricks/databricks-dolly-15k dataset"""
    
    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        return {
            'instruction': example.get('instruction', ''),
            'input': example.get('context', ''),
            'output': example.get('response', '')
        }


class OpenAssistantDataProcessor(HuggingFaceDataProcessor):
    """Processor for OpenAssistant/oasst1 dataset"""
    
    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        # This is a more complex conversation dataset
        # Extract the first assistant response to a human message
        return {
            'instruction': example.get('text', ''),
            'input': '',
            'output': example.get('text', '')  # Simplified - you may want to process conversations differently
        }


class WizardLMDataProcessor(HuggingFaceDataProcessor):
    """Processor for WizardLM/WizardLM_evol_instruct_V2_196k dataset"""
    
    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        return {
            'instruction': example.get('instruction', ''),
            'input': '',
            'output': example.get('output', '')
        }


class DataProcessorFactory:
    """Factory class for creating data processors"""
    
    @staticmethod
    def create_processor(dataset_name: str, tokenizer: PreTrainedTokenizer, 
                        data_path: str, max_length: int = 2048, **kwargs) -> BaseDataProcessor:
        """Create appropriate data processor based on dataset name"""
        
        processor_map = {
            'alpaca': AlpacaDataProcessor,
            'conversation': ConversationDataProcessor,
            'custom': CustomDataProcessor,
            'huggingface': HuggingFaceDataProcessor,
            # Popular HuggingFace datasets
            'alpaca-gpt4': AlpacaGPT4DataProcessor,
            'dolly': DollyDataProcessor,
            'oasst1': OpenAssistantDataProcessor,
            'wizardlm': WizardLMDataProcessor,
        }
        
        if dataset_name not in processor_map:
            # Try to auto-detect dataset type
            from pathlib import Path
            if os.path.exists(data_path):
                if data_path.endswith(('.json', '.jsonl')):
                    processor_class = AlpacaDataProcessor
                elif data_path.endswith(('.csv', '.tsv')):
                    processor_class = CustomDataProcessor
                else:
                    raise ValueError(f"Unsupported file format: {data_path}")
            else:
                # Assume it's a HuggingFace dataset
                processor_class = HuggingFaceDataProcessor
        else:
            processor_class = processor_map[dataset_name]
        
        return processor_class(tokenizer, data_path, max_length, **kwargs)


# Example usage for extending with new dataset types
class MyCustomDataProcessor(BaseDataProcessor):
    """Example of how to extend for custom dataset formats"""
    
    def load_raw_data(self) -> Dict[str, Any]:
        """Implement your custom data loading logic"""
        # Your implementation here
        pass
    
    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        """Implement your custom example formatting"""
        # Your implementation here
        pass
