/**
 * Dropzone & Document Upload Component
 */

import { ApiClient } from "../api.js";
import { State } from "../state.js";

export const DropzoneComponent = {
  containerId: "dropzoneContainer",

  render() {
    const container = document.getElementById(this.containerId);
    if (!container) return;

    container.innerHTML = `
      <div class="bg-dark-900 border border-slate-800 rounded-2xl p-5 shadow-xl relative overflow-hidden flex flex-col justify-between">
        
        <div>
          <!-- Title & Formats -->
          <div class="flex items-center justify-between mb-4">
            <h3 class="text-sm font-bold text-white flex items-center space-x-2">
              <i data-lucide="upload-cloud" class="h-4 w-4 text-teal-400"></i>
              <span>Document Ingestion Dropzone</span>
            </h3>
            <span class="text-[10px] px-2 py-0.5 rounded font-mono font-bold bg-dark-950 text-slate-400 border border-slate-800 uppercase">
              Multi-Format
            </span>
          </div>

          <!-- Drag and Drop Area -->
          <div id="dropZoneArea" 
            ondragover="window.handleDragOver(event)" 
            ondragleave="window.handleDragLeave(event)" 
            ondrop="window.handleFileDrop(event)"
            onclick="document.getElementById('hiddenFileInput').click()"
            class="border-2 border-dashed border-slate-700/80 hover:border-teal-500/60 rounded-xl p-6 sm:p-8 text-center cursor-pointer transition bg-dark-950/40 hover:bg-dark-950/70 group">
            
            <input type="file" id="hiddenFileInput" class="hidden" onchange="window.handleFileInputChange(event)" />
            
            <div class="h-12 w-12 rounded-xl bg-slate-800/80 group-hover:bg-teal-500/10 group-hover:text-teal-400 text-slate-400 mx-auto flex items-center justify-center mb-3 transition shadow-inner">
              <i data-lucide="file-up" class="h-6 w-6"></i>
            </div>
            <p class="text-xs font-semibold text-slate-200">
              Drag & drop files here, or <span class="text-teal-400 group-hover:underline">browse</span>
            </p>
            <p class="text-[10px] text-slate-400 mt-1">PDF, DOCX, XLSX, CSV, HTML, PNG, JPG (up to 100MB)</p>
          </div>

          <!-- Selected File Card (hidden by default) -->
          <div id="selectedFileCard" class="hidden mt-3 bg-dark-850 border border-slate-700/80 rounded-xl p-3.5 flex items-center justify-between">
            <div class="flex items-center space-x-3 overflow-hidden">
              <div class="h-9 w-9 rounded-lg bg-teal-500/10 border border-teal-500/30 flex items-center justify-center text-teal-400 flex-shrink-0">
                <i data-lucide="file-check" class="h-4 w-4"></i>
              </div>
              <div class="truncate">
                <p id="selectedFileName" class="text-xs font-semibold text-white truncate">document.pdf</p>
                <p id="selectedFileSize" class="text-[10px] text-slate-400">1.2 MB</p>
              </div>
            </div>
            <button onclick="window.clearSelectedFile(event)" class="text-slate-400 hover:text-rose-400 p-1 rounded-lg transition">
              <i data-lucide="x" class="h-4 w-4"></i>
            </button>
          </div>
        </div>

        <div id="uploadRuleErrorBanner" class="hidden mt-3 p-3 rounded-xl bg-rose-500/10 border border-rose-500/40 text-xs text-rose-300 leading-relaxed"></div>

        <!-- Submit Button -->
        <div class="mt-4 pt-3 border-t border-slate-800">
          <button id="btnInitiateIngestion" onclick="window.triggerDocumentUpload()" disabled
            class="w-full py-2.5 px-4 rounded-xl text-xs font-bold transition flex items-center justify-center space-x-2 bg-slate-800 text-slate-500 cursor-not-allowed">
            <i data-lucide="play" class="h-3.5 w-3.5"></i>
            <span id="btnUploadText">Initiate Agent 01 Ingestion Pipeline</span>
          </button>
        </div>

      </div>
    `;

    if (window.lucide) {
      window.lucide.createIcons();
    }
  }
};

